"""
Hand FX — el takibi efektleri + havada yazi sistemi

Jestler:
  Tek isaret parmagi -> YAZI
  Yumruk             -> SILGI
  Diger              -> EFEKT (secili moda gore)

Klavye:  1/2/3 = mod | T = iz ac/kapa | R = palet | C = temizle
         S = kaydet | Q/ESC = cikis
"""

import math
import os
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

from hand_common import (BASE_DIR, TIPS, FPSCounter, GestureStabilizer, Timestamp,
                         clamp01, create_landmarker, detect_hands, dist, finger_states,
                         lerp_color, open_camera, put_text)

# ═══════════════════════════════════════════════════════════════════════════
#  AYARLAR
# ═══════════════════════════════════════════════════════════════════════════
MAX_HANDS      = 2
DET_CONF       = 0.65
TRACK_CONF     = 0.55

TRAIL_LEN      = 18
TRAIL_FADE     = 0.72     # mod 3 iz sonumleme
GLOW_R         = 14
GLOW_ALPHA     = 0.35     # parlama katmani yogunlugu

DRAW_LIFETIME  = 15.0     # cizgi ekranda kac saniye kalir
DRAW_FADE      = 3.0      # son kac saniyede solar
DRAW_THICK     = 4
ERASE_RADIUS   = 60
MIN_DRAW_DIST  = 4        # titresimi onlemek icin min hareket (px)
MAX_DRAW_JUMP  = 160      # takip kopmasinda ekran boyu cizgi cekilmesin

WINDOW = "Hand FX"

# Renk paletleri (BGR)
PALETTES = [
    {"name": "Neon",   "A": (0, 255, 220),  "B": (200, 0, 255),  "tip": (0, 200, 255), "draw": (0, 255, 220)},
    {"name": "Gunes",  "A": (0, 100, 255),  "B": (0, 220, 255),  "tip": (0, 60, 255),  "draw": (0, 150, 255)},
    {"name": "Matrix", "A": (0, 230, 60),   "B": (0, 180, 30),   "tip": (80, 255, 80), "draw": (0, 240, 60)},
    {"name": "Plazma", "A": (255, 30, 180), "B": (60, 255, 200), "tip": (200, 0, 255), "draw": (255, 60, 200)},
]

CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)
MODE_NAMES = {1: "Iskelet", 2: "Parlama", 3: "Iz Birakma"}
GESTURE_LABELS = {
    "draw":   ("YAZI",  (0, 255, 180)),
    "erase":  ("SILGI", (0, 80, 255)),
    "normal": ("EFEKT", (180, 210, 255)),
}


# ═══════════════════════════════════════════════════════════════════════════
#  PARLAMA KATMANI
#  Eskiden her glow_line/glow_circle cagrisi tam ekran np.zeros + addWeighted
#  yapiyordu (el basina ~30, cizim segmenti basina 1). Artik tum parlamalar
#  tek katmana cizilip karede bir kez birlestiriliyor.
# ═══════════════════════════════════════════════════════════════════════════
class Glow:
    def __init__(self):
        self.ov = None
        self.dirty = False

    def begin(self, shape):
        if self.ov is None or self.ov.shape != shape:
            self.ov = np.zeros(shape, np.uint8)
        elif self.dirty:
            self.ov.fill(0)
        self.dirty = False

    def line(self, canvas, p1, p2, color, thick=2):
        cv2.line(self.ov, p1, p2, color, thick * 4, cv2.LINE_AA)
        cv2.line(canvas, p1, p2, color, thick, cv2.LINE_AA)
        self.dirty = True

    def circle(self, canvas, center, r, color, spread=3):
        cv2.circle(self.ov, center, r * spread, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, center, max(2, r // 3), (255, 255, 255), -1, cv2.LINE_AA)
        self.dirty = True

    def apply(self, canvas):
        if not self.dirty:
            return
        h, w = canvas.shape[:2]
        small = cv2.resize(self.ov, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (9, 9), 0)
        glow = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(glow, GLOW_ALPHA, canvas, 1.0, 0, canvas)


# ═══════════════════════════════════════════════════════════════════════════
#  JEST
# ═══════════════════════════════════════════════════════════════════════════
def classify_gesture(pts):
    """'draw' = yalnizca isaret acik, 'erase' = yumruk, 'normal' = diger."""
    fs = finger_states(pts)
    if not any(fs[1:]):                       # bas parmak acik olsa da yumruk
        return "erase"
    if fs[1] and not (fs[2] or fs[3] or fs[4]):
        return "draw"
    return "normal"


def gesture_params(pts):
    hand_sz = dist(pts[0], pts[9]) + 1e-6
    pinch = 1.0 - clamp01(dist(pts[4], pts[8]), 15, hand_sz * 1.4)
    palm_c = ((pts[0][0] + pts[5][0] + pts[17][0]) // 3,
              (pts[0][1] + pts[5][1] + pts[17][1]) // 3)
    span = clamp01(sum(dist(palm_c, pts[t]) for t in TIPS) / len(TIPS), 25, hand_sz * 2.0)
    return pinch, span


def palm_center(pts):
    return (pts[0][0] + pts[9][0]) // 2, (pts[0][1] + pts[9][1]) // 2


# ═══════════════════════════════════════════════════════════════════════════
#  CIZIM KATMANI — segmentler zamanli saklanir, otomatik silinir
# ═══════════════════════════════════════════════════════════════════════════
class DrawLayer:
    def __init__(self):
        self.segments = deque()   # (p1, p2, color, born)

    def add(self, p1, p2, color):
        self.segments.append((p1, p2, color, time.perf_counter()))

    def purge(self, now):
        while self.segments and now - self.segments[0][3] > DRAW_LIFETIME:
            self.segments.popleft()

    def erase_near(self, center, radius):
        cx, cy = center
        r2 = radius * radius
        self.segments = deque(
            s for s in self.segments
            if ((s[0][0] + s[1][0]) / 2 - cx) ** 2 + ((s[0][1] + s[1][1]) / 2 - cy) ** 2 > r2)

    def clear(self):
        self.segments.clear()

    def draw_to(self, canvas, glow: Glow, now):
        for p1, p2, color, born in self.segments:
            fade = max(0.1, clamp01(DRAW_LIFETIME - (now - born), 0, DRAW_FADE))
            c = lerp_color((0, 0, 0), color, fade)
            glow.line(canvas, p1, p2, c, DRAW_THICK)

    def __len__(self):
        return len(self.segments)


# ═══════════════════════════════════════════════════════════════════════════
#  ANA SINIF
# ═══════════════════════════════════════════════════════════════════════════
class HandFX:
    def __init__(self):
        self.detector = create_landmarker(MAX_HANDS, DET_CONF, track_conf=TRACK_CONF)
        self.cap = open_camera()
        self.ts = Timestamp()
        self.fps = FPSCounter(20)
        self.stab = GestureStabilizer(5)
        self.glow = Glow()

        self.mode = 2
        self.trail_on = True
        self.pal_idx = 0

        self.trails = {}          # {el: {tip: deque}}
        self.acc_canvas = None    # mod 3 birikimli iz
        self.draw_layer = DrawLayer()
        self.last_draw_pt = {}
        self.erase_anim = []      # [(merkez, yaricap, dogum)]
        self.last_erase_anim = 0.0
        self.notifications = deque()

    def palette(self):
        return PALETTES[self.pal_idx % len(PALETTES)]

    # ── Efektler ─────────────────────────────────────────────────────────
    def draw_skeleton(self, canvas, pts, pal):
        n = len(CONNECTIONS)
        for i, (a, b) in enumerate(CONNECTIONS):
            self.glow.line(canvas, pts[a], pts[b], lerp_color(pal["A"], pal["B"], i / n))
        for i, pt in enumerate(pts):
            if i in TIPS:
                self.glow.circle(canvas, pt, GLOW_R, pal["tip"])
            else:
                cv2.circle(canvas, pt, 4, pal["A"], -1, cv2.LINE_AA)
                cv2.circle(canvas, pt, 4, (255, 255, 255), 1, cv2.LINE_AA)

    @staticmethod
    def draw_tip_web(canvas, pts, pinch, pal):
        tips = [pts[i] for i in TIPS]
        c = lerp_color(pal["A"], pal["B"], pinch)
        for i in range(len(tips)):
            for j in range(i + 1, len(tips)):
                alpha = max(0.0, 1 - dist(tips[i], tips[j]) / 380.0)
                if alpha >= 0.04:
                    cv2.line(canvas, tips[i], tips[j], lerp_color((0, 0, 0), c, 0.4 + 0.6 * alpha),
                             max(1, int(3 * alpha * (1 + pinch))), cv2.LINE_AA)

    def draw_pinch_bridge(self, canvas, pts, pinch, pal):
        if pinch < 0.05:
            return
        p1, p2 = pts[4], pts[8]
        c = lerp_color(pal["A"], (255, 255, 255), pinch)
        self.glow.line(canvas, p1, p2, c, max(1, int(5 * pinch)))
        if pinch > 0.45:
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            self.glow.circle(canvas, mid, max(2, int(GLOW_R * pinch * 1.4)), c)

    def push_trail(self, key, pts):
        tr = self.trails.setdefault(key, {t: deque(maxlen=TRAIL_LEN) for t in TIPS})
        for t in TIPS:
            tr[t].append(pts[t])

    def draw_trail(self, canvas, key, pal):
        for hist in self.trails.get(key, {}).values():
            n = len(hist)
            for k in range(1, n):
                a = (k / n) ** 1.6
                cv2.line(canvas, hist[k - 1], hist[k], lerp_color((10, 10, 10), pal["tip"], a),
                         max(1, int(4 * a)), cv2.LINE_AA)

    # ── Yazi / silgi ─────────────────────────────────────────────────────
    def handle_draw(self, key, pts, pal):
        tip = pts[8]
        prev = self.last_draw_pt.get(key)
        if prev is not None:
            d = dist(prev, tip)
            if d < MIN_DRAW_DIST:
                return                  # cok kucuk hareket: noktayi ilerletme
            if d <= MAX_DRAW_JUMP:
                self.draw_layer.add(prev, tip, pal["draw"])
        self.last_draw_pt[key] = tip

    def handle_erase(self, pts, now):
        c = palm_center(pts)
        self.draw_layer.erase_near(c, ERASE_RADIUS)
        if now - self.last_erase_anim > 0.08:       # animasyon spam'ini sinirla
            self.erase_anim.append((c, ERASE_RADIUS, now))
            self.last_erase_anim = now

    def draw_erase_anim(self, canvas, now):
        alive = []
        for center, r, born in self.erase_anim:
            age = now - born
            if age > 0.4:
                continue
            a = 1.0 - age / 0.4
            cv2.circle(canvas, center, int(r * (1 + age * 2)), lerp_color((0, 0, 0), (0, 60, 255), a),
                       max(1, int(3 * a)), cv2.LINE_AA)
            alive.append((center, r, born))
        self.erase_anim = alive

    @staticmethod
    def draw_cursor(canvas, pts, pal, now):
        tip = pts[8]
        pulse = int(GLOW_R + 6 * abs(math.sin(now * 5)))
        cv2.circle(canvas, tip, pulse, pal["draw"], 2, cv2.LINE_AA)
        cv2.circle(canvas, tip, 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, tip, 5, pal["draw"], 2, cv2.LINE_AA)

    @staticmethod
    def draw_fist_indicator(canvas, pts):
        c = palm_center(pts)
        cv2.circle(canvas, c, ERASE_RADIUS, (0, 60, 255), 2, cv2.LINE_AA)
        put_text(canvas, "SIL", (c[0] - 18, c[1] + 6), 0.65, (0, 120, 255), 2)

    # ── Bildirim / HUD ───────────────────────────────────────────────────
    def notify(self, text, color=(0, 230, 200)):
        self.notifications.append((text, color, time.perf_counter()))

    def draw_notifications(self, canvas, now):
        H, W = canvas.shape[:2]
        while self.notifications and now - self.notifications[0][2] > 2.0:
            self.notifications.popleft()
        for i, (text, color, born) in enumerate(self.notifications):
            a = 1.0 - max(0.0, now - born - 1.4) / 0.6
            put_text(canvas, text, (W // 2 - len(text) * 9, H // 2 - 40 + i * 36), 0.9,
                     lerp_color((0, 0, 0), color, a), 2)

    def draw_hud(self, canvas, fps, gesture_map, hands, now):
        H, W = canvas.shape[:2]
        pal = self.palette()

        panel = canvas[8:185, 8:260]
        cv2.addWeighted(panel, 0.3, np.full_like(panel, (12, 8, 8)), 0.7, 0, panel)
        cv2.rectangle(canvas, (8, 8), (260, 185), (60, 90, 110), 1)
        lines = [
            (f"FPS  {fps:5.1f}", (0, 230, 200)),
            (f"Mod  {MODE_NAMES[self.mode]} [1/2/3]", (180, 210, 255)),
            (f"Palet  {pal['name']} [R]", (180, 210, 255)),
            (f"Cizim  {len(self.draw_layer)} seg", (180, 210, 255)),
            (f"Eller  {len(hands)}   Iz {'acik' if self.trail_on else 'kapali'} [T]", (180, 210, 255)),
            ("C:Temizle  S:Kaydet", (120, 160, 200)),
        ]
        for i, (text, col) in enumerate(lines):
            put_text(canvas, text, (18, 35 + i * 27), 0.5, col)

        # Her el icin jest rozeti
        for key, (pts, label) in hands.items():
            lbl, col = GESTURE_LABELS[gesture_map.get(key, "normal")]
            wx, wy = pts[0]
            tw = len(lbl) * 12 + 16
            cv2.rectangle(canvas, (wx - tw // 2, wy + 22), (wx + tw // 2, wy + 46), (10, 10, 15), -1)
            cv2.rectangle(canvas, (wx - tw // 2, wy + 22), (wx + tw // 2, wy + 46), col, 1)
            put_text(canvas, lbl, (wx - tw // 2 + 8, wy + 41), 0.52, col)
            put_text(canvas, label[0], (wx - 6, wy + 18), 0.55, (160, 160, 220))

        hint = "Q/ESC:Cikis | 1-2-3:Mod | T:Iz | R:Palet | C:Temizle | S:Kaydet"
        put_text(canvas, hint, (W // 2 - 300, H - 8), 0.4, (80, 110, 130))

        # En eski segmentin kalan omru
        if self.draw_layer.segments:
            age = now - self.draw_layer.segments[0][3]
            ratio = max(0.0, 1.0 - age / DRAW_LIFETIME)
            bar_col = lerp_color((0, 60, 255), (0, 230, 100), ratio)
            cv2.rectangle(canvas, (10, H - 30), (10 + int((W - 70) * ratio), H - 24), bar_col, -1)
            cv2.rectangle(canvas, (10, H - 30), (W - 60, H - 24), (50, 60, 80), 1)
            put_text(canvas, f"{max(0.0, DRAW_LIFETIME - age):.0f}s", (W - 52, H - 22), 0.42, bar_col)

    # ── Ana dongu ────────────────────────────────────────────────────────
    def run(self):
        print("=" * 58)
        print("  El Takip + Yazi Sistemi hazir — kamera aciliyor...")
        print("  Tek parmak -> YAZI  |  Yumruk -> SILGI  |  Acik el -> EFEKT")
        print("  Q / ESC ile cikabilirsin.")
        print("=" * 58)
        try:
            self._loop()
        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            self.detector.close()
            print("Program kapatildi.")

    def _loop(self):
        while True:
            ok, frame = self.cap.read()
            if not ok:
                print("[HATA] Kamera goruntusu alinamiyor!")
                break
            frame = cv2.flip(frame, 1)
            now = time.perf_counter()
            hands = detect_hands(self.detector, frame, self.ts)
            pal = self.palette()

            if self.acc_canvas is None or self.acc_canvas.shape != frame.shape:
                self.acc_canvas = np.zeros_like(frame)

            # Mod 3: kamera yerine sonumlenen iz tuvali
            if self.mode == 3:
                cv2.convertScaleAbs(self.acc_canvas, self.acc_canvas, TRAIL_FADE)
                canvas = self.acc_canvas.copy()
            else:
                canvas = frame.copy()

            self.glow.begin(canvas.shape)
            self.draw_layer.purge(now)
            self.draw_layer.draw_to(canvas, self.glow, now)

            gesture_map = {}
            for key, (pts, _label) in hands.items():
                g = self.stab.update(key, classify_gesture(pts))
                gesture_map[key] = g
                pinch, span = gesture_params(pts)

                if g == "draw":
                    self.handle_draw(key, pts, pal)
                    self.draw_cursor(canvas, pts, pal, now)
                    for a, b in ((0, 5), (5, 6), (6, 7), (7, 8)):
                        self.glow.line(canvas, pts[a], pts[b], pal["A"], 1)
                elif g == "erase":
                    self.last_draw_pt.pop(key, None)
                    self.handle_erase(pts, now)
                    self.draw_fist_indicator(canvas, pts)
                else:
                    self.last_draw_pt.pop(key, None)
                    if self.mode == 1:
                        self.draw_skeleton(canvas, pts, pal)
                    elif self.mode == 2:
                        self.draw_skeleton(canvas, pts, pal)
                        self.draw_tip_web(canvas, pts, pinch, pal)
                        self.draw_pinch_bridge(canvas, pts, pinch, pal)
                    else:
                        r = int(GLOW_R * (1.0 + span * 0.6))
                        for t in TIPS:
                            cv2.circle(self.acc_canvas, pts[t], r, pal["tip"], -1, cv2.LINE_AA)
                            self.glow.circle(canvas, pts[t], r // 2, pal["tip"])
                        self.draw_tip_web(canvas, pts, pinch, pal)
                    if self.trail_on and self.mode != 3:
                        self.draw_trail(canvas, key, pal)

                self.push_trail(key, pts)

            # Kaybolan ellerin durumunu temizle — yeniden gorundugunde
            # eski konumdan cizgi/iz cekilmesin
            for d in (self.last_draw_pt, self.trails):
                for key in list(d):
                    if key not in hands:
                        del d[key]
            self.stab.forget_except(hands)

            self.glow.apply(canvas)
            self.draw_erase_anim(canvas, now)
            clean = canvas.copy()   # 'S' ile HUD'suz kayit

            self.draw_hud(canvas, self.fps.tick(), gesture_map, hands, now)
            self.draw_notifications(canvas, now)
            cv2.imshow(WINDOW, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("1"), ord("2"), ord("3")):
                self.mode = key - ord("0")
                self.acc_canvas.fill(0)
                self.notify(f"Mod: {MODE_NAMES[self.mode]}")
            elif key == ord("t"):
                self.trail_on = not self.trail_on
                self.notify(f"Iz: {'acik' if self.trail_on else 'kapali'}", (200, 200, 120))
            elif key == ord("r"):
                self.pal_idx += 1
                self.notify(f"Palet: {self.palette()['name']}", (200, 150, 255))
            elif key == ord("c"):
                self.draw_layer.clear()
                self.notify("Cizim temizlendi!", (0, 100, 255))
            elif key == ord("s"):
                fname = os.path.join(BASE_DIR, f"cizim_{datetime.now():%Y%m%d_%H%M%S}.png")
                if cv2.imwrite(fname, clean):
                    self.notify(f"Kaydedildi: {os.path.basename(fname)}", (0, 230, 100))
                else:
                    self.notify("Kaydetme basarisiz!", (0, 0, 255))


if __name__ == "__main__":
    HandFX().run()
