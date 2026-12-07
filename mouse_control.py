"""
El ile fare kontrolu.

  Isaret parmagi          -> imleci hareket ettir
  Bas + isaret cimdik     -> sol tik (cimdik basili kalirsa surukle)
  Isaret + orta (V)       -> yukari/asagi kaydirma
  Yumruk                  -> imleci durdur; 1.2 sn tutarsan fare modundan cik

Guvenlik: pyautogui FAILSAFE acik — fareyi ekranin bir kosesine gotururse
kontrol aninda birakilir. Mod degisince basili tus her zaman birakilir.
"""

from __future__ import annotations

import time

import cv2

from hand_common import dist, finger_states, put_text

MARGIN       = 0.18    # kamera karesinin kenarlari kullanilmaz (koselere ulasmak kolaylasir)
SMOOTH       = 0.35
PINCH_DOWN   = 0.28    # el boyuna gore cimdik esikleri (histerezis)
PINCH_UP     = 0.42
CLICK_FREEZE = 0.15    # tik aninda imlec kipirdamasin
SCROLL_GAIN  = 0.6
EXIT_HOLD    = 1.2


class PyAutoGuiBackend:
    def __init__(self):
        import pyautogui
        pyautogui.PAUSE = 0
        pyautogui.FAILSAFE = True
        self.pg = pyautogui

    def size(self):
        return tuple(self.pg.size())

    def move(self, x, y):
        self.pg.moveTo(x, y)

    def down(self):
        self.pg.mouseDown()

    def up(self):
        self.pg.mouseUp()

    def scroll(self, n):
        self.pg.scroll(n)


class MouseController:
    def __init__(self, backend=None):
        self.backend = backend
        self.error = ""
        self.reset()

    def reset(self):
        self.sx = self.sy = None
        self.pressed = False
        self.freeze_until = 0.0
        self.scroll_y = None
        self.fist_since = None
        self.status = "Hazir"

    def ensure(self) -> bool:
        """Arka ucu yukle (pyautogui). Basarisizsa error dolar."""
        if self.backend is not None:
            return True
        try:
            self.backend = PyAutoGuiBackend()
        except Exception as exc:
            self.error = f"pyautogui kullanilamiyor: {exc}. Kurulum: pip install pyautogui"
            return False
        return True

    def release(self):
        if self.pressed and self.backend is not None:
            try:
                self.backend.up()
            except Exception:
                pass
        self.pressed = False

    def update(self, pts, shape, now=None):
        """
        Tek elin noktalarini isle. Donus: None, "exit" (yumruk tutuldu) ya da
        "failsafe" (pyautogui koseye gitti / hata).
        """
        now = time.perf_counter() if now is None else now
        if pts is None:
            self.release()
            self.scroll_y = self.fist_since = None
            self.status = "El yok"
            return None
        try:
            return self._update(pts, shape, now)
        except Exception as exc:     # FailSafeException dahil
            self.release()
            self.error = f"Fare kontrolu durduruldu: {exc.__class__.__name__}"
            return "failsafe"

    def _update(self, pts, shape, now):
        h, w = shape[:2]
        fs = finger_states(pts)
        size = max(20.0, dist(pts[0], pts[9]))

        if not any(fs[1:]):                                   # yumruk: dur / cik
            self.release()
            self.scroll_y = None
            self.fist_since = self.fist_since or now
            self.status = "Durduruldu (yumruk tut = cik)"
            return "exit" if now - self.fist_since >= EXIT_HOLD else None
        self.fist_since = None

        if fs[1] and fs[2] and not (fs[3] or fs[4]):          # V: kaydir
            self.release()
            y = pts[8][1]
            if self.scroll_y is not None:
                amount = int((self.scroll_y - y) * SCROLL_GAIN)
                if amount:
                    self.backend.scroll(amount)
            self.scroll_y = y
            self.status = "Kaydirma"
            return None
        self.scroll_y = None

        # Hareket
        sw, sh = self.backend.size()
        nx = (pts[8][0] / w - MARGIN) / (1 - 2 * MARGIN)
        ny = (pts[8][1] / h - MARGIN) / (1 - 2 * MARGIN)
        tx = min(max(nx, 0.0), 1.0) * (sw - 1)
        ty = min(max(ny, 0.0), 1.0) * (sh - 1)
        if self.sx is None:
            self.sx, self.sy = tx, ty
        else:
            self.sx += (tx - self.sx) * SMOOTH
            self.sy += (ty - self.sy) * SMOOTH
        if now >= self.freeze_until:
            self.backend.move(int(self.sx), int(self.sy))

        # Cimdik = tik / surukle
        pinch = dist(pts[4], pts[8]) / size
        if not self.pressed and pinch < PINCH_DOWN:
            self.backend.down()
            self.pressed, self.freeze_until = True, now + CLICK_FREEZE
        elif self.pressed and pinch > PINCH_UP:
            self.backend.up()
            self.pressed, self.freeze_until = False, now + CLICK_FREEZE
        self.status = "Tik basili" if self.pressed else "Hareket"
        return None

    def draw(self, canvas, pts, color=(0, 255, 220)):
        h, w = canvas.shape[:2]
        x1, y1 = int(w * MARGIN), int(h * MARGIN)
        x2, y2 = int(w * (1 - MARGIN)), int(h * (1 - MARGIN))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        put_text(canvas, "Fare alani", (x1 + 6, y1 - 8), 0.5, color)
        put_text(canvas, f"Fare: {self.status}", (x1 + 6, y2 + 24), 0.6, color, 1)
        if pts is not None:
            tip = pts[8]
            cv2.circle(canvas, tip, 14 if self.pressed else 9, (0, 0, 255) if self.pressed else color,
                       -1 if self.pressed else 2, cv2.LINE_AA)
            cv2.line(canvas, pts[4], pts[8], (200, 200, 200), 1, cv2.LINE_AA)
