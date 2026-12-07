"""
Hand Tracking FX PRO — parcacik efektleri + havada cizim

Jestler:
  Tek isaret parmagi -> CIZIM (hiza gore kalinlasan firca)
  Yumruk             -> SILGI
  Diger              -> efekt modu

Klavye:  1/2/3 = mod | R = palet | C = temizle | S = kaydet | Q/ESC = cikis
"""

import math
import os
import random
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

from hand_common import (BASE_DIR, TIPS, FPSCounter, GestureStabilizer, Timestamp,
                         create_landmarker, detect_hands, dist, finger_states,
                         lerp_color, open_camera, put_text)

# ════════════════════════════════════════════════════════════
#  YAPILANDIRMA
# ════════════════════════════════════════════════════════════
MAX_HANDS     = 2
DET_CONF      = 0.75
TRACK_CONF    = 0.65

DRAW_LIFE     = 12.0     # cizgi omru (sn)
FADE_TIME     = 2.0      # son kac saniyede solar
PEN_THICK_MAX = 8
PEN_THICK_MIN = 2
ERASE_R       = 60
MIN_DIST      = 2.0
MAX_JUMP      = 150      # bundan uzun sicramalar cizilmez (takip kopmasi)

SMOOTH_A      = 0.65
GLOW_R        = 10
BLUR_KER      = (15, 15)
ACC_DECAY     = 0.85     # mod 3 iz sonumleme katsayisi
MAX_PARTICLES = 600

WINDOW = "Hand Tracking FX PRO"

# Renkler BGR
PALETTES = [
    {"name": "Siber",  "A": (0, 255, 220), "B": (200, 0, 255), "tip": (0, 200, 255), "pen": (0, 255, 200)},
    {"name": "Ates",   "A": (0, 120, 255), "B": (0, 220, 255), "tip": (0, 80, 255),  "pen": (0, 160, 255)},
    {"name": "Toksik", "A": (0, 230, 60),  "B": (0, 180, 30),  "tip": (80, 255, 80), "pen": (0, 240, 60)},
    {"name": "Kozmik", "A": (255, 30, 180), "B": (60, 255, 200), "tip": (200, 0, 255), "pen": (255, 80, 200)},
]

CONNS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)
MODE_NAMES = {1: "Iskelet", 2: "Parlama+Ag", 3: "Iz"}


# ════════════════════════════════════════════════════════════
#  SINIFLAR
# ════════════════════════════════════════════════════════════
class Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "color", "size")

    def __init__(self, x, y, color):
        self.x, self.y = float(x), float(y)
        self.vx = random.uniform(-4, 4)
        self.vy = random.uniform(-4, 4)
        self.life = 1.0
        self.color = color
        self.size = random.randint(2, 6)

    def update(self) -> bool:
        self.x += self.vx
        self.y += self.vy
        self.vy += 0.15          # hafif yercekimi
        self.life -= 0.04
        return self.life > 0


class EMA:
    """Ussel yumusatma + anlik hiz (px/sn)."""

    def __init__(self, alpha=SMOOTH_A):
        self.alpha = alpha
        self.reset()

    def update(self, x, y, now):
        if self.x is None:
            self.x, self.y, self.t = float(x), float(y), now
            return int(self.x), int(self.y), 0.0
        dt = max(1e-3, now - self.t)
        nx = self.alpha * x + (1 - self.alpha) * self.x
        ny = self.alpha * y + (1 - self.alpha) * self.y
        speed = math.hypot(nx - self.x, ny - self.y) / dt
        self.x, self.y, self.t = nx, ny, now
        return int(nx), int(ny), speed

    def reset(self):
        self.x = self.y = self.t = None


class DrawLayer:
    """Segment: (x1, y1, x2, y2, (B,G,R), kalinlik, dogum_zamani)"""

    def __init__(self):
        self.segs = deque()

    def add(self, p1, p2, color, thickness, now):
        self.segs.append((p1[0], p1[1], p2[0], p2[1], color, thickness, now))

    def purge(self, now):
        while self.segs and now - self.segs[0][6] > DRAW_LIFE:
            self.segs.popleft()

    def clear(self):
        self.segs.clear()

    def erase_near(self, cx, cy):
        r2 = ERASE_R * ERASE_R
        self.segs = deque(
            s for s in self.segs
            if ((s[0] + s[2]) / 2 - cx) ** 2 + ((s[1] + s[3]) / 2 - cy) ** 2 > r2)

    def render(self, canvas, now):
        if not self.segs:
            return
        glow = np.zeros_like(canvas)
        sharp = np.zeros_like(canvas)
        for x1, y1, x2, y2, color, thick, born in self.segs:
            fade = min(1.0, (DRAW_LIFE - (now - born)) / FADE_TIME)
            if fade <= 0:
                continue
            col = tuple(int(c * fade) for c in color)   # renk BGR olarak korunur
            cv2.line(glow, (x1, y1), (x2, y2), col, thick + 6, cv2.LINE_AA)
            cv2.line(sharp, (x1, y1), (x2, y2), col, thick, cv2.LINE_AA)
        glow = cv2.GaussianBlur(glow, BLUR_KER, 0)
        cv2.add(canvas, glow, canvas)
        cv2.copyTo(sharp, cv2.cvtColor(sharp, cv2.COLOR_BGR2GRAY), canvas)


# ════════════════════════════════════════════════════════════
#  ANA MOTOR
# ════════════════════════════════════════════════════════════
class HandFX:
    def __init__(self):
        self.det = create_landmarker(MAX_HANDS, DET_CONF, track_conf=TRACK_CONF)
        self.cap = open_camera()
        self.ts = Timestamp()
        self.fps = FPSCounter()
        self.stab = GestureStabilizer()

        self.mode = 2
        self.pal_idx = 0
        self.layer = DrawLayer()
        self.ema = {}
        self.last_pt = {}
        self.particles = []
        self.acc = None
        self.notifs = deque()

    def pal(self):
        return PALETTES[self.pal_idx % len(PALETTES)]

    @staticmethod
    def classify(pts):
        fs = finger_states(pts)
        if not any(fs[1:]):
            return "erase"
        if fs[1] and not (fs[2] or fs[3] or fs[4]):
            return "draw"
        return "normal"

    def process_draw(self, key, pt, p, now):
        ema = self.ema.setdefault(key, EMA())
        sx, sy, speed = ema.update(*pt, now)
        prev = self.last_pt.get(key)
        # Hizli hareket -> ince cizgi
        thick = int(max(PEN_THICK_MIN, PEN_THICK_MAX - speed * 0.005))
        if prev is not None and MIN_DIST <= dist(prev, (sx, sy)) <= MAX_JUMP:
            self.layer.add(prev, (sx, sy), p["pen"], thick, now)
        self.last_pt[key] = (sx, sy)
        return sx, sy

    def stop_draw(self, key):
        self.last_pt.pop(key, None)
        if key in self.ema:
            self.ema[key].reset()

    def render_particles(self, canvas):
        alive = []
        for p in self.particles:
            if p.update():
                # Kararmak yerine kuculerek kaybolur (kamera ustunde siyah nokta birakmaz)
                r = max(1, int(p.size * p.life))
                cv2.circle(canvas, (int(p.x), int(p.y)), r, p.color, -1, cv2.LINE_AA)
                alive.append(p)
        self.particles = alive[-MAX_PARTICLES:]

    @staticmethod
    def draw_tip_web(canvas, pts, p):
        tips = [pts[i] for i in TIPS]
        for i in range(len(tips)):
            for j in range(i + 1, len(tips)):
                a = max(0.0, 1 - dist(tips[i], tips[j]) / 380.0)
                if a > 0.05:
                    cv2.line(canvas, tips[i], tips[j], lerp_color(p["A"], p["B"], a),
                             max(1, int(3 * a)), cv2.LINE_AA)

    def notify(self, text, color=(0, 230, 200)):
        self.notifs.append((text, color, time.perf_counter()))

    def draw_hud(self, canvas, fps, n_hands, now):
        p = self.pal()
        H, W = canvas.shape[:2]
        put_text(canvas, f"FPS: {fps:.1f} | Mod: {MODE_NAMES[self.mode]} | "
                 f"Palet: {p['name']} | Eller: {n_hands}", (15, 30), 0.6, (200, 250, 200))
        put_text(canvas, "1/2/3:Mod  R:Palet  C:Temizle  S:Kaydet  Q:Cikis",
                 (15, H - 15), 0.45, (130, 150, 160))
        while self.notifs and now - self.notifs[0][2] > 2.0:
            self.notifs.popleft()
        for i, (text, color, born) in enumerate(self.notifs):
            a = 1.0 - max(0.0, now - born - 1.4) / 0.6
            put_text(canvas, text, (W // 2 - len(text) * 8, H // 2 + i * 34), 0.8,
                     lerp_color((0, 0, 0), color, a), 2)

    def save(self, canvas):
        fname = os.path.join(BASE_DIR, f"cizim_{datetime.now():%Y%m%d_%H%M%S}.png")
        if cv2.imwrite(fname, canvas):
            self.notify(f"Kaydedildi: {os.path.basename(fname)}", (0, 230, 100))
        else:
            self.notify("Kaydetme basarisiz!", (0, 0, 255))

    def run(self):
        try:
            self._loop()
        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            self.det.close()

    def _loop(self):
        while True:
            ok, frame = self.cap.read()
            if not ok:
                print("[HATA] Kamera goruntusu alinamiyor!")
                break
            frame = cv2.flip(frame, 1)
            now = time.perf_counter()
            hands = detect_hands(self.det, frame, self.ts)

            if self.acc is None or self.acc.shape != frame.shape:
                self.acc = np.zeros_like(frame)
            # Iz katmani her karede soner (eskiden el gorunurken hic sonmuyordu)
            cv2.convertScaleAbs(self.acc, self.acc, ACC_DECAY)

            p = self.pal()
            canvas = frame.copy()
            cv2.add(canvas, self.acc, canvas)

            self.layer.purge(now)
            self.layer.render(canvas, now)

            for key, (pts, _label) in hands.items():
                g = self.stab.update(key, self.classify(pts))

                if g == "draw":
                    sx, sy = self.process_draw(key, pts[8], p, now)
                    cv2.circle(canvas, (sx, sy), 8, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(canvas, (sx, sy), 12, p["pen"], 2, cv2.LINE_AA)
                    continue

                self.stop_draw(key)
                if g == "erase":
                    cx, cy = (pts[0][0] + pts[9][0]) // 2, (pts[0][1] + pts[9][1]) // 2
                    self.layer.erase_near(cx, cy)
                    cv2.circle(canvas, (cx, cy), ERASE_R, (0, 0, 255), 2, cv2.LINE_AA)
                    put_text(canvas, "SIL", (cx - 18, cy + 6), 0.65, (0, 120, 255), 2)
                    continue

                if self.mode in (1, 2):
                    for a, b in CONNS:
                        cv2.line(canvas, pts[a], pts[b], p["A"], 2, cv2.LINE_AA)
                    for t in TIPS:
                        cv2.circle(canvas, pts[t], GLOW_R, p["tip"], -1, cv2.LINE_AA)
                    if self.mode == 2:
                        self.draw_tip_web(canvas, pts, p)
                        for t in TIPS:
                            if random.random() > 0.4:
                                self.particles.append(Particle(*pts[t], p["tip"]))
                else:  # mod 3: iz birakma
                    for t in TIPS:
                        cv2.circle(self.acc, pts[t], int(GLOW_R * 1.5), p["tip"], -1, cv2.LINE_AA)

            self.render_particles(canvas)

            # Gorunmeyen ellerin durumunu temizle (yeniden gorununce sicrama olmasin)
            for key in list(self.last_pt):
                if key not in hands:
                    self.stop_draw(key)
            self.stab.forget_except(hands)

            self.draw_hud(canvas, self.fps.tick(), len(hands), now)
            cv2.imshow(WINDOW, canvas)

            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k in (ord("1"), ord("2"), ord("3")):
                self.mode = k - ord("0")
                self.notify(f"Mod: {MODE_NAMES[self.mode]}")
            elif k == ord("r"):
                self.pal_idx += 1
                self.notify(f"Palet: {self.pal()['name']}", (200, 150, 255))
            elif k == ord("c"):
                self.layer.clear()
                self.acc.fill(0)
                self.notify("Cizim temizlendi!", (0, 100, 255))
            elif k == ord("s"):
                self.save(canvas)


if __name__ == "__main__":
    HandFX().run()
