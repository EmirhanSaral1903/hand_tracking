"""
Hand FX — tek uygulamada tum el takibi efektleri

Modlar (1-8):
  1 Isin      — iki el arasi parlayan isinlar, iskelet ve parmak isinlari
  2 Iskelet   — renk gecisli parlayan el iskeleti
  3 Parlama   — iskelet + parmak ucu agi + cimdik koprusu
  4 Parcacik  — parmak uclarindan sacilan parcaciklar
  5 Iz        — parmak uclari ekranda sonumlenen iz birakir
  6 Enerji    — iki avucun arasinda sarj olan, firlatilabilen enerji topu
  7 Oyun      — balon patlatma mini oyunu
  8 Fare      — bilgisayarin faresini elle kontrol et

Jestler (mod 1-6, G ile ac/kapa):
  Tek isaret parmagi        -> havada yazi/cizim
  Isaret + orta (V isareti) -> kalem kalkik: imlec hareket eder, cizmez
  Yumruk                    -> silgi

Klavye:  1-8 mod | R palet | Z geri al | P kalici cizim | T parmak izi
         G jestle cizim | A sese tepki | M menu | H HUD | C temizle
         S ekran goruntusu | V video | SPACE oyunu yeniden baslat | Q/ESC cikis

Ornek:   python main.py --mode 6 --camera 1 --width 960 --height 540
"""

from __future__ import annotations

import argparse
import math
import os
import queue
import random
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

import settings
from audio_level import AudioLevel
from balloon_game import BalloonGame
from energy_ball import EnergyBall
from hand_common import (CONNECTIONS, DATA_DIR, TIPS, FPSCounter, GestureStabilizer,
                         Timestamp, clamp01, create_landmarker, detect_hands, dist,
                         finger_states, lerp_color, open_camera, put_text)
from mouse_control import MouseController
from touch_menu import TouchMenu

WINDOW = "Hand FX"

MODES = {1: "Isin", 2: "Iskelet", 3: "Parlama", 4: "Parcacik", 5: "Iz",
         6: "Enerji", 7: "Oyun", 8: "Fare"}
DRAW_MODES = (1, 2, 3, 4, 5, 6)          # jestle cizim/silginin calistigi modlar
GAME_MODE, MOUSE_MODE = 7, 8

# Renk paletleri (BGR)
PALETTES = [
    {"name": "Neon",   "A": (0, 255, 220),  "B": (200, 0, 255),  "tip": (0, 200, 255), "draw": (0, 255, 220)},
    {"name": "Ates",   "A": (0, 120, 255),  "B": (0, 220, 255),  "tip": (0, 80, 255),  "draw": (0, 160, 255)},
    {"name": "Matrix", "A": (0, 230, 60),   "B": (0, 180, 30),   "tip": (80, 255, 80), "draw": (0, 240, 60)},
    {"name": "Plazma", "A": (255, 30, 180), "B": (60, 255, 200), "tip": (200, 0, 255), "draw": (255, 60, 200)},
]
PALETTE_NAMES = [pl["name"] for pl in PALETTES]

# Mod 1 (isin) baglantilari
SAME_HAND_RAYS = ((4, 8), (8, 12), (12, 16), (16, 20), (4, 20), (0, 8), (0, 12))
INTER_HAND_PAIRS = ((4, 4), (8, 8), (12, 12), (16, 16), (20, 20), (4, 8), (8, 4))

GESTURE_BADGES = {
    "draw":   ("YAZI",  (0, 255, 180)),
    "hover":  ("KALEM KALKIK", (230, 230, 230)),
    "erase":  ("SILGI", (0, 80, 255)),
    "normal": ("EFEKT", (180, 210, 255)),
}

MENU_ITEMS = [(f"{k} {v}", f"mode:{k}") for k, v in MODES.items()] + [
    ("Palet", "palette"), ("Geri al", "undo"), ("Kalici", "permanent"), ("Temizle", "clear")]

KEYMAP = {
    27: "quit", ord("q"): "quit", ord("Q"): "quit",
    ord("r"): "palette", ord("R"): "palette", ord("z"): "undo", ord("Z"): "undo",
    ord("p"): "permanent", ord("P"): "permanent", ord("t"): "trail", ord("T"): "trail",
    ord("g"): "draw", ord("G"): "draw", ord("a"): "audio", ord("A"): "audio",
    ord("m"): "menu", ord("M"): "menu", ord("h"): "hud", ord("H"): "hud",
    ord("c"): "clear", ord("C"): "clear", ord("s"): "save", ord("S"): "save",
    ord("v"): "record", ord("V"): "record", ord(" "): "restart",
}
KEYMAP.update({ord(str(k)): f"mode:{k}" for k in MODES})

# Sabit ayarlar
TRAIL_LEN      = 18
GLOW_R         = 14
ERASE_RADIUS   = 60
DRAW_FADE      = 3.0
PEN_THICK_MAX  = 7
PEN_THICK_MIN  = 2
MIN_DRAW_DIST  = 3
MAX_DRAW_JUMP  = 160
SMOOTH_ALPHA   = 0.65
ACC_DECAY      = 0.85
MAX_PARTICLES  = 600
REC_FPS        = 30      # video kaydi FPS'i (gercek zamanli hiz korunur)
GLOW_STRENGTH  = 0.6


# ═══════════════════════════════════════════════════════════════════════════
#  KOMUT SATIRI + KAYITLI AYARLAR
# ═══════════════════════════════════════════════════════════════════════════
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Hand FX — webcam ile el takibi efektleri, havada cizim, oyun ve fare kontrolu. "
                    "Belirtilmeyen secenekler config.json'daki son ayarlardan gelir.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("kamera")
    g.add_argument("--camera", default=None,
                   help="kamera numarasi ya da video dosyasi yolu (varsayilan: son kullanilan / 0)")
    g.add_argument("--width", type=int, default=1280, help="goruntu genisligi")
    g.add_argument("--height", type=int, default=720, help="goruntu yuksekligi")
    g.add_argument("--fps", type=int, default=60, help="istenen kamera FPS'i")
    g.add_argument("--no-mirror", action="store_true", help="goruntuyu aynalama")

    g = p.add_argument_group("el takibi")
    g.add_argument("--hands", type=int, default=2, choices=range(1, 5), metavar="1-4",
                   help="ayni anda takip edilecek el sayisi")
    g.add_argument("--det-conf", type=float, default=0.65, help="algilama guven esigi (0-1)")
    g.add_argument("--track-conf", type=float, default=0.55, help="takip guven esigi (0-1)")

    g = p.add_argument_group("gorunum")
    g.add_argument("--mode", type=int, default=None, choices=sorted(MODES),
                   help="baslangic modu: " + ", ".join(f"{k}={v}" for k, v in MODES.items())
                   + " (varsayilan: son kullanilan)")
    g.add_argument("--palette", default=None, choices=PALETTE_NAMES,
                   help="baslangic paleti (varsayilan: son kullanilan)")
    g.add_argument("--draw-life", type=float, default=15.0,
                   help="cizimlerin ekranda kalma suresi (sn)")
    g.add_argument("--permanent", action="store_true", help="cizimler solmasin")
    g.add_argument("--audio", action="store_true", help="efektler mikrofona tepki versin")
    g.add_argument("--no-draw", action="store_true", help="jestle cizim/silgi kapali baslasin")
    g.add_argument("--no-trail", action="store_true", help="parmak izi kapali baslasin")
    g.add_argument("--no-hud", action="store_true", help="bilgi paneli gizli baslasin")
    g.add_argument("--no-menu", action="store_true", help="dokunmatik menu gizli baslasin")

    g = p.add_argument_group("kayit ve ayarlar")
    g.add_argument("--save-dir", default=DATA_DIR,
                   help="ekran goruntusu (S) ve video (V) kayit klasoru")
    g.add_argument("--record", action="store_true", help="video kaydi acik baslasin")
    g.add_argument("--config", default=settings.CONFIG_PATH, help="ayar dosyasi")
    g.add_argument("--reset-config", action="store_true",
                   help="kayitli ayarlari yok say (cikista varsayilanlarla uzerine yazilir)")
    g.add_argument("--no-thread", action="store_true",
                   help="kamera/takibi ana is parcaciginda calistir (hata ayiklama icin)")

    args = p.parse_args(argv)
    for name in ("det_conf", "track_conf"):
        if not 0.0 <= getattr(args, name) <= 1.0:
            p.error(f"--{name.replace('_', '-')} 0 ile 1 arasinda olmali")
    if args.width < 160 or args.height < 120:
        p.error("cozunurluk en az 160x120 olmali")
    if args.draw_life <= 0:
        p.error("--draw-life pozitif olmali")

    # Belirtilmeyenleri kayitli ayarlardan doldur
    cfg = dict(settings.DEFAULTS) if args.reset_config else settings.load(args.config)
    if args.mode is None:
        args.mode = cfg["mode"] if cfg["mode"] in MODES and cfg["mode"] != MOUSE_MODE else 3
    if args.palette is None:
        args.palette = cfg["palette"] if cfg["palette"] in PALETTE_NAMES else PALETTE_NAMES[0]
    if args.camera is None:
        args.camera = cfg["camera"] or "0"
    args.cfg = cfg
    return args


# ═══════════════════════════════════════════════════════════════════════════
#  PARLAMA KATMANI — tum parlamalar tek katmana cizilir, karede bir kez
#  yari cozunurlukte bulaniklastirilir
# ═══════════════════════════════════════════════════════════════════════════
class Glow:
    def __init__(self, strength=GLOW_STRENGTH, kernel=11):
        self.strength, self.kernel = strength, kernel
        self.ov = None
        self.dirty = False

    def begin(self, shape):
        if self.ov is None or self.ov.shape != shape:
            self.ov = np.zeros(shape, np.uint8)
        elif self.dirty:
            self.ov.fill(0)
        self.dirty = False

    def line(self, canvas, p1, p2, color, thick=2, glow_thick=None):
        cv2.line(self.ov, p1, p2, color, glow_thick or thick * 4, cv2.LINE_AA)
        cv2.line(canvas, p1, p2, color, thick, cv2.LINE_AA)
        self.dirty = True

    def circle(self, canvas, center, r, color, glow_r=None, core=None):
        cv2.circle(self.ov, center, glow_r or r * 3, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, center, r, core or color, -1, cv2.LINE_AA)
        self.dirty = True

    def apply(self, canvas):
        if not self.dirty:
            return
        h, w = canvas.shape[:2]
        small = cv2.resize(self.ov, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (self.kernel, self.kernel), 0)
        glow = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(glow, self.strength, canvas, 1.0, 0, canvas)


# ═══════════════════════════════════════════════════════════════════════════
#  JEST
# ═══════════════════════════════════════════════════════════════════════════
def classify_action(fs):
    """
    'draw'  = yalnizca isaret acik, 'hover' = isaret + orta acik (kalem kalkik),
    'erase' = yumruk, 'normal' = diger.
    """
    if not any(fs[1:]):
        return "erase"
    if fs[1] and not (fs[2] or fs[3] or fs[4]):
        return "draw"
    if fs[1] and fs[2] and not (fs[3] or fs[4]):
        return "hover"
    return "normal"


def gesture_name(fs):
    n = sum(fs)
    if n == 0:
        return "Fist"
    if n == 5:
        return "Open Hand"
    if fs[1] and n == 1:
        return "Pointing"
    if fs[1] and fs[2] and n == 2:
        return "Peace"
    if fs[0] and n == 1:
        return "Thumb Up"
    if fs[1] and fs[4] and n == 2:
        return "Rock"
    return f"Custom({n})"


def pinch_and_span(pts):
    hand_sz = dist(pts[0], pts[9]) + 1e-6
    pinch = 1.0 - clamp01(dist(pts[4], pts[8]), 15, hand_sz * 1.4)
    palm = ((pts[0][0] + pts[5][0] + pts[17][0]) // 3, (pts[0][1] + pts[5][1] + pts[17][1]) // 3)
    span = clamp01(sum(dist(palm, pts[t]) for t in TIPS) / len(TIPS), 25, hand_sz * 2.0)
    return pinch, span


def palm_center(pts):
    return (pts[0][0] + pts[9][0]) // 2, (pts[0][1] + pts[9][1]) // 2


# ═══════════════════════════════════════════════════════════════════════════
#  YARDIMCI SINIFLAR
# ═══════════════════════════════════════════════════════════════════════════
class EMA:
    """Ussel yumusatma + anlik hiz (px/sn) — titremeyen, hiza duyarli firca."""

    def __init__(self, alpha=SMOOTH_ALPHA):
        self.alpha = alpha
        self.reset()

    def update(self, x, y, now):
        if self.x is None:
            self.x, self.y, self.t = float(x), float(y), now
            return (int(x), int(y)), 0.0
        dt = max(1e-3, now - self.t)
        nx = self.alpha * x + (1 - self.alpha) * self.x
        ny = self.alpha * y + (1 - self.alpha) * self.y
        speed = math.hypot(nx - self.x, ny - self.y) / dt
        self.x, self.y, self.t = nx, ny, now
        return (int(nx), int(ny)), speed

    def reset(self):
        self.x = self.y = self.t = None


class Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "color", "size")

    def __init__(self, x, y, color):
        self.x, self.y = float(x), float(y)
        self.vx, self.vy = random.uniform(-4, 4), random.uniform(-4, 4)
        self.life = 1.0
        self.color = color
        self.size = random.randint(2, 6)

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.vy += 0.15
        self.life -= 0.04
        return self.life > 0


class DrawLayer:
    """
    Segmentler [p1, p2, renk, kalinlik, dogum, cizgi_no] olarak saklanir.
    Ayni cizgi_no = kalem kaldirilmadan cizilmis tek cizgi (geri alma birimi).
    """

    def __init__(self, lifetime, permanent=False):
        self.lifetime = lifetime
        self.permanent = permanent
        self.segments = deque()

    def add(self, p1, p2, color, thick, now, stroke):
        self.segments.append((p1, p2, color, thick, now, stroke))

    def purge(self, now):
        if self.permanent:
            return
        while self.segments and now - self.segments[0][4] > self.lifetime:
            self.segments.popleft()

    def set_permanent(self, on, now):
        self.permanent = on
        if not on:   # kalici moddan cikinca cizimler hemen kaybolmasin: sure bastan baslar
            self.segments = deque((p1, p2, c, t, now, s) for p1, p2, c, t, _b, s in self.segments)

    def erase_near(self, center, radius):
        cx, cy = center
        r2 = radius * radius
        self.segments = deque(
            s for s in self.segments
            if ((s[0][0] + s[1][0]) / 2 - cx) ** 2 + ((s[0][1] + s[1][1]) / 2 - cy) ** 2 > r2)

    def undo(self) -> bool:
        """Son cizilen cizgiyi tamamen sil."""
        if not self.segments:
            return False
        last = max(s[5] for s in self.segments)
        self.segments = deque(s for s in self.segments if s[5] != last)
        return True

    def clear(self):
        self.segments.clear()

    def draw_to(self, canvas, glow, now):
        for p1, p2, color, thick, born, _s in self.segments:
            fade = 1.0 if self.permanent else \
                max(0.1, clamp01(self.lifetime - (now - born), 0, DRAW_FADE))
            glow.line(canvas, p1, p2, lerp_color((0, 0, 0), color, fade), thick, thick + 6)

    def __len__(self):
        return len(self.segments)


# ═══════════════════════════════════════════════════════════════════════════
#  GORUNTU HATTI — kamera okuma + el takibi arka planda
#  Ana is parcacigi bir kareyi cizerken sonraki kare okunup isleniyor.
#  Her kare kendi el verisiyle birlikte gelir (efektler kaymaz).
# ═══════════════════════════════════════════════════════════════════════════
class FramePipeline:
    def __init__(self, cap, detector, mirror=True, threaded=True):
        self.cap, self.detector, self.mirror = cap, detector, mirror
        self.ts = Timestamp()
        self.error = None
        self._q = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread = None
        if threaded:
            self._thread = threading.Thread(target=self._run, name="tracker", daemon=True)
            self._thread.start()

    def _process(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        if self.mirror:
            frame = cv2.flip(frame, 1)
        return frame, detect_hands(self.detector, frame, self.ts)

    def _put(self, item):
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def _run(self):
        try:
            while not self._stop.is_set():
                item = self._process()
                self._put(item)
                if item is None:
                    return
        except Exception as exc:   # hatayi ana is parcacigina ilet
            self.error = exc
            self._put(None)

    def get(self):
        """(kare, eller) ya da kaynak bittiyse None."""
        if self._thread is None:
            return self._process()
        while True:
            try:
                item = self._q.get(timeout=0.5)
            except queue.Empty:
                if self._thread.is_alive():
                    continue
                item = None
            if item is None and self.error is not None:
                raise self.error
            return item

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)


# ═══════════════════════════════════════════════════════════════════════════
#  UYGULAMA
# ═══════════════════════════════════════════════════════════════════════════
class HandFX:
    def __init__(self, args, mouse_backend=None):
        self.args = args
        cfg = args.cfg
        self.detector = create_landmarker(args.hands, args.det_conf, track_conf=args.track_conf)
        self.cap = open_camera(args.camera, args.width, args.height, args.fps)
        self.pipe = None   # run() icinde baslatilir
        self.fps = FPSCounter(20)
        self.stab = GestureStabilizer(5)
        self.glow = Glow()

        self.mode = args.mode
        self.prev_mode = args.mode if args.mode != MOUSE_MODE else 3
        self.pal_idx = PALETTE_NAMES.index(args.palette)
        self.trail_on = cfg["trail"] and not args.no_trail
        self.draw_on = cfg["draw"] and not args.no_draw
        self.hud_on = cfg["hud"] and not args.no_hud
        self.menu_on = cfg["menu"] and not args.no_menu

        self.draw_layer = DrawLayer(args.draw_life, permanent=cfg["permanent"] or args.permanent)
        self.stroke_no = 0
        self.cur_stroke = {}       # {el: aktif cizgi numarasi}
        self.ema = {}
        self.last_draw_pt = {}
        self.trails = {}
        self.particles = []
        self.acc = None
        self.erase_anim = []
        self.last_erase_anim = 0.0
        self.notifications = deque()
        self.last_clean = None
        self.last_t = time.perf_counter()

        self.menu = TouchMenu(MENU_ITEMS)
        self.energy = EnergyBall()
        self.game = BalloonGame(cfg["high_score"])
        self.mouse = MouseController(mouse_backend)
        self.audio = AudioLevel()
        self.boost = 0.0
        if cfg["audio"] or args.audio:
            self.toggle_audio()

        self.rec = None            # cv2.VideoWriter
        self.rec_path = ""
        self.rec_start = 0.0
        self.rec_frames = 0
        self.recorded_once = False

    @property
    def pal(self):
        return PALETTES[self.pal_idx % len(PALETTES)]

    # ── Efektler ─────────────────────────────────────────────────────────
    def fx_beam_hand(self, canvas, pts):
        b = self.boost
        for a, c in CONNECTIONS:
            self.glow.line(canvas, pts[a], pts[c], (255, 90, 20), 2 + int(b * 2))
        for a, c in SAME_HAND_RAYS:
            t = min(1.0, dist(pts[a], pts[c]) / 300)
            self.glow.line(canvas, pts[a], pts[c], (int(255 * t), int(80 + 120 * (1 - t)), 255), 1,
                           5 + int(b * 8))
        for j, pt in enumerate(pts):
            tip = j in TIPS
            self.glow.circle(canvas, pt, 5 if tip else 4, (50, 50, 255) if tip else (30, 200, 255),
                             glow_r=int((10 if tip else 9) * (1 + b)))

    def fx_beam_between(self, canvas, lm0, lm1):
        b = self.boost
        for ai, bi in INTER_HAND_PAIRS:
            pa, pb = lm0[ai], lm1[bi]
            t = min(1.0, dist(pa, pb) / 600)        # yakin = beyaz, uzak = magenta
            color = (int(200 + 55 * t), int(50 * (1 - t)), int(200 + 55 * (1 - t)))
            self.glow.line(canvas, pa, pb, color, max(1, int(3 * (1 - t) + 1 + b * 3)))
        self.glow.line(canvas, lm0[0], lm1[0], (180, 0, 255), 3 + int(b * 4), 16 + int(b * 20))

    def fx_skeleton(self, canvas, pts):
        pal = self.pal
        n = len(CONNECTIONS)
        for i, (a, b) in enumerate(CONNECTIONS):
            self.glow.line(canvas, pts[a], pts[b], lerp_color(pal["A"], pal["B"], i / n))
        for i, pt in enumerate(pts):
            if i in TIPS:
                self.glow.circle(canvas, pt, max(2, GLOW_R // 3), pal["tip"],
                                 int(GLOW_R * 2 * (1 + self.boost)), core=(255, 255, 255))
            else:
                cv2.circle(canvas, pt, 4, pal["A"], -1, cv2.LINE_AA)
                cv2.circle(canvas, pt, 4, (255, 255, 255), 1, cv2.LINE_AA)

    def fx_tip_web(self, canvas, pts, pinch):
        tips = [pts[i] for i in TIPS]
        c = lerp_color(self.pal["A"], self.pal["B"], pinch)
        for i in range(len(tips)):
            for j in range(i + 1, len(tips)):
                a = max(0.0, 1 - dist(tips[i], tips[j]) / 380.0)
                if a >= 0.04:
                    cv2.line(canvas, tips[i], tips[j], lerp_color((0, 0, 0), c, 0.4 + 0.6 * a),
                             max(1, int(3 * a * (1 + pinch))), cv2.LINE_AA)

    def fx_pinch_bridge(self, canvas, pts, pinch):
        if pinch < 0.05:
            return
        p1, p2 = pts[4], pts[8]
        c = lerp_color(self.pal["A"], (255, 255, 255), pinch)
        self.glow.line(canvas, p1, p2, c, max(1, int(5 * pinch)))
        if pinch > 0.45:
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            r = max(2, int(GLOW_R * pinch * 1.4))
            self.glow.circle(canvas, mid, max(2, r // 3), c, r * 3, core=(255, 255, 255))

    def fx_particles_emit(self, pts):
        chance = 0.6 + 0.4 * self.boost
        for t in TIPS:
            for _ in range(1 + int(self.boost * 3)):
                if random.random() < chance:
                    self.particles.append(Particle(*pts[t], self.pal["tip"]))

    def render_particles(self, canvas):
        alive = []
        for p in self.particles:
            if p.update():
                cv2.circle(canvas, (int(p.x), int(p.y)), max(1, int(p.size * p.life)),
                           p.color, -1, cv2.LINE_AA)
                alive.append(p)
        self.particles = alive[-MAX_PARTICLES:]

    def push_trail(self, key, pts):
        tr = self.trails.setdefault(key, {t: deque(maxlen=TRAIL_LEN) for t in TIPS})
        for t in TIPS:
            tr[t].append(pts[t])

    def draw_trail(self, canvas, key):
        for hist in self.trails.get(key, {}).values():
            n = len(hist)
            for k in range(1, n):
                a = (k / n) ** 1.6
                c = lerp_color((0, 0, 0), self.pal["tip"], a)
                # Eklemeli parlama katmanina ciz: sonuk kisimlar kararmak yerine kaybolur
                cv2.line(self.glow.ov, hist[k - 1], hist[k], c, max(2, int(8 * a)), cv2.LINE_AA)
                if a > 0.5:
                    cv2.line(canvas, hist[k - 1], hist[k], c, max(1, int(3 * a)), cv2.LINE_AA)
                self.glow.dirty = True

    def render_effect(self, canvas, key, pts):
        """Secili moda gore 'normal' jestteki eli ciz (mod 1-6)."""
        pinch, span = pinch_and_span(pts)
        if self.mode == 1:
            self.fx_beam_hand(canvas, pts)
        elif self.mode == 2:
            self.fx_skeleton(canvas, pts)
        elif self.mode == 3:
            self.fx_skeleton(canvas, pts)
            self.fx_tip_web(canvas, pts, pinch)
            self.fx_pinch_bridge(canvas, pts, pinch)
        elif self.mode == 4:
            for a, b in CONNECTIONS:
                cv2.line(canvas, pts[a], pts[b], self.pal["A"], 2, cv2.LINE_AA)
            for t in TIPS:
                cv2.circle(canvas, pts[t], 10, self.pal["tip"], -1, cv2.LINE_AA)
            self.fx_tip_web(canvas, pts, pinch)
            self.fx_particles_emit(pts)
        elif self.mode == 5:
            r = int(GLOW_R * (1.0 + span * 0.6 + self.boost))
            for t in TIPS:
                cv2.circle(self.acc, pts[t], r, self.pal["tip"], -1, cv2.LINE_AA)
            self.fx_tip_web(canvas, pts, pinch)
        elif self.mode == 6:
            for a, b in CONNECTIONS:   # sade iskelet; asil gorsel enerji topu
                cv2.line(canvas, pts[a], pts[b], lerp_color((0, 0, 0), self.pal["A"], 0.6), 1, cv2.LINE_AA)
        if self.trail_on and self.mode in (2, 3, 4):
            self.draw_trail(canvas, key)

    # ── Cizim / silgi ────────────────────────────────────────────────────
    def handle_draw(self, canvas, key, pts, now):
        ema = self.ema.setdefault(key, EMA())
        tip, speed = ema.update(*pts[8], now)
        prev = self.last_draw_pt.get(key)
        if prev is None:
            self.stroke_no += 1               # yeni cizgi (geri alma birimi)
            self.cur_stroke[key] = self.stroke_no
            self.last_draw_pt[key] = tip
        elif dist(prev, tip) >= MIN_DRAW_DIST:
            if dist(prev, tip) <= MAX_DRAW_JUMP:
                thick = int(max(PEN_THICK_MIN, PEN_THICK_MAX - speed * 0.005))
                self.draw_layer.add(prev, tip, self.pal["draw"], thick, now, self.cur_stroke[key])
            self.last_draw_pt[key] = tip
        # Nabiz gibi atan imlec + isaret parmagi
        for a, b in ((0, 5), (5, 6), (6, 7), (7, 8)):
            self.glow.line(canvas, pts[a], pts[b], self.pal["A"], 1)
        pulse = int(GLOW_R + 6 * abs(math.sin(now * 5)))
        cv2.circle(canvas, tip, pulse, self.pal["draw"], 2, cv2.LINE_AA)
        cv2.circle(canvas, tip, 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, tip, 5, self.pal["draw"], 2, cv2.LINE_AA)

    def handle_hover(self, canvas, key, pts, now):
        """Kalem kalkik: imlec takip eder ama cizmez; sonraki cizgi kopuk baslar."""
        ema = self.ema.setdefault(key, EMA())
        tip, _ = ema.update(*pts[8], now)
        self.last_draw_pt.pop(key, None)
        col = self.pal["draw"]
        cv2.circle(canvas, tip, 10, col, 1, cv2.LINE_AA)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cv2.line(canvas, (tip[0] + dx * 5, tip[1] + dy * 5),
                     (tip[0] + dx * 15, tip[1] + dy * 15), col, 1, cv2.LINE_AA)
        cv2.circle(canvas, tip, 2, (255, 255, 255), -1, cv2.LINE_AA)

    def stop_draw(self, key):
        self.last_draw_pt.pop(key, None)
        if key in self.ema:
            self.ema[key].reset()

    def handle_erase(self, canvas, pts, now):
        c = palm_center(pts)
        self.draw_layer.erase_near(c, ERASE_RADIUS)
        if now - self.last_erase_anim > 0.08:
            self.erase_anim.append((c, now))
            self.last_erase_anim = now
        cv2.circle(canvas, c, ERASE_RADIUS, (0, 60, 255), 2, cv2.LINE_AA)
        put_text(canvas, "SIL", (c[0] - 18, c[1] + 6), 0.65, (0, 120, 255), 2)

    def draw_erase_anim(self, canvas, now):
        alive = []
        for center, born in self.erase_anim:
            age = now - born
            if age <= 0.4:
                a = 1.0 - age / 0.4
                cv2.circle(canvas, center, int(ERASE_RADIUS * (1 + age * 2)),
                           lerp_color((0, 0, 0), (0, 60, 255), a), max(1, int(3 * a)), cv2.LINE_AA)
                alive.append((center, born))
        self.erase_anim = alive

    # ── HUD ──────────────────────────────────────────────────────────────
    def notify(self, text, color=(0, 230, 200)):
        self.notifications.append((text, color, time.perf_counter()))
        while len(self.notifications) > 4:
            self.notifications.popleft()

    def draw_notifications(self, canvas, now):
        H, W = canvas.shape[:2]
        while self.notifications and now - self.notifications[0][2] > 2.0:
            self.notifications.popleft()
        for i, (text, color, born) in enumerate(self.notifications):
            a = 1.0 - max(0.0, now - born - 1.4) / 0.6
            put_text(canvas, text, (W // 2 - len(text) * 9, H // 2 - 40 + i * 36), 0.9,
                     lerp_color((0, 0, 0), color, a), 2)

    def draw_hud(self, canvas, fps, hands, actions, names, now):
        H, W = canvas.shape[:2]
        x2, y2 = min(W - 1, 310), min(H - 1, 236)
        panel = canvas[8:y2, 8:x2]
        cv2.addWeighted(panel, 0.3, np.full_like(panel, (12, 8, 8)), 0.7, 0, panel)
        cv2.rectangle(canvas, (8, 8), (x2, y2), (60, 90, 110), 1)
        fc = (0, 255, 120) if fps > 30 else (0, 220, 255) if fps > 15 else (0, 80, 255)
        onoff = lambda v: "acik" if v else "kapali"  # noqa: E731
        extra = ""
        if self.mode == 6:
            extra = self.energy.status()
        elif self.mode == MOUSE_MODE:
            extra = self.mouse.status
        lines = [
            (f"FPS  {fps:5.1f}", fc),
            (f"Mod  {self.mode} {MODES[self.mode]}  [1-8]", (180, 210, 255)),
            (f"Palet  {self.pal['name']}  [R]", (180, 210, 255)),
            (f"Eller  {len(hands)}   Cizim  {len(self.draw_layer)} seg", (180, 210, 255)),
            (f"Jest  {' | '.join(names) if names else '-'}", (255, 200, 50)),
            (f"Cizim {onoff(self.draw_on)} [G]  Kalici {onoff(self.draw_layer.permanent)} [P]",
             (120, 160, 200)),
            (f"Iz {onoff(self.trail_on)} [T]  Ses {onoff(self.audio.active)} [A]", (120, 160, 200)),
        ]
        if extra:
            lines.append((extra, (0, 255, 255)))
        for i, (text, col) in enumerate(lines[:8]):
            put_text(canvas, text, (18, 33 + i * 26), 0.5, col)
        if self.audio.active:     # ses seviyesi cubugu
            cv2.rectangle(canvas, (200, 186), (200 + int(100 * self.boost), 194), (0, 200, 255), -1)
            cv2.rectangle(canvas, (200, 186), (300, 194), (80, 90, 100), 1)

        if self.mode in DRAW_MODES:
            for key, (pts, label) in hands.items():
                lbl, col = GESTURE_BADGES[actions.get(key, "normal")]
                wx, wy = pts[0]
                tw = len(lbl) * 12 + 16
                cv2.rectangle(canvas, (wx - tw // 2, wy + 22), (wx + tw // 2, wy + 46), (10, 10, 15), -1)
                cv2.rectangle(canvas, (wx - tw // 2, wy + 22), (wx + tw // 2, wy + 46), col, 1)
                put_text(canvas, lbl, (wx - tw // 2 + 8, wy + 41), 0.52, col)
                put_text(canvas, label[0], (wx - 6, wy + 18), 0.55, (160, 160, 220))

        put_text(canvas, "1-8:Mod R:Palet Z:Geri P:Kalici T:Iz G:Cizim A:Ses M:Menu H:HUD "
                 "C:Temizle S:Foto V:Video Q:Cikis", (10, H - 8), 0.4, (100, 130, 150))

        if self.draw_layer.segments and not self.draw_layer.permanent:
            age = now - self.draw_layer.segments[0][4]
            life = self.draw_layer.lifetime
            ratio = max(0.0, 1.0 - age / life)
            bar_col = lerp_color((0, 60, 255), (0, 230, 100), ratio)
            cv2.rectangle(canvas, (10, H - 30), (10 + int((W - 70) * ratio), H - 24), bar_col, -1)
            cv2.rectangle(canvas, (10, H - 30), (W - 60, H - 24), (50, 60, 80), 1)
            put_text(canvas, f"{max(0.0, life - age):.0f}s", (W - 52, H - 22), 0.42, bar_col)

    # ── Aksiyonlar (klavye + dokunmatik menu) ────────────────────────────
    def set_mode(self, mode, now):
        if mode == self.mode:
            return
        if mode == MOUSE_MODE and not self.mouse.ensure():
            self.notify("Fare modu acilamadi", (0, 0, 255))
            print("[HATA]", self.mouse.error)
            return
        if self.mode == MOUSE_MODE:
            self.mouse.release()
        else:
            self.prev_mode = self.mode
        self.mode = mode
        if self.acc is not None:
            self.acc.fill(0)
        self.particles.clear()
        self.energy.reset()
        self.mouse.reset()
        if mode == GAME_MODE:
            self.game.start(now)
        self.notify(f"Mod: {MODES[mode]}")
        if mode == MOUSE_MODE:
            self.notify("Yumrugu 1 sn tut = fare modundan cik", (200, 200, 120))

    def toggle_audio(self):
        if self.audio.active:
            self.audio.stop()
            self.boost = 0.0
            self.notify("Sese tepki: kapali", (200, 200, 120))
        elif self.audio.start():
            self.notify("Sese tepki: acik", (200, 200, 120))
        else:
            self.notify("Mikrofon acilamadi", (0, 0, 255))
            print("[UYARI] Mikrofon acilamadi:", self.audio.error)

    def do_action(self, action, now=None) -> bool:
        """Aksiyonu uygula. False donerse uygulama kapanir."""
        now = time.perf_counter() if now is None else now
        onoff = lambda v: "acik" if v else "kapali"  # noqa: E731
        if action == "quit":
            return False
        if action.startswith("mode:"):
            self.set_mode(int(action[5:]), now)
        elif action == "palette":
            self.pal_idx = (self.pal_idx + 1) % len(PALETTES)
            self.notify(f"Palet: {self.pal['name']}", (200, 150, 255))
        elif action == "undo":
            self.notify("Geri alindi" if self.draw_layer.undo() else "Geri alinacak cizim yok",
                        (200, 200, 120))
        elif action == "permanent":
            self.draw_layer.set_permanent(not self.draw_layer.permanent, now)
            self.notify(f"Kalici cizim: {onoff(self.draw_layer.permanent)}", (200, 200, 120))
        elif action == "trail":
            self.trail_on = not self.trail_on
            self.notify(f"Parmak izi: {onoff(self.trail_on)}", (200, 200, 120))
        elif action == "draw":
            self.draw_on = not self.draw_on
            self.notify(f"Jestle cizim: {onoff(self.draw_on)}", (200, 200, 120))
        elif action == "audio":
            self.toggle_audio()
        elif action == "menu":
            self.menu_on = not self.menu_on
        elif action == "hud":
            self.hud_on = not self.hud_on
        elif action == "clear":
            self.draw_layer.clear()
            if self.acc is not None:
                self.acc.fill(0)
            self.notify("Cizim temizlendi!", (0, 100, 255))
        elif action == "save" and self.last_clean is not None:
            self.save(self.last_clean)
        elif action == "record" and self.last_clean is not None:
            if self.rec is None:
                self.start_recording(self.last_clean.shape)
            else:
                self.stop_recording()
        elif action == "restart" and self.mode == GAME_MODE:
            self.game.start(now)
        return True

    def save(self, img):
        os.makedirs(self.args.save_dir, exist_ok=True)
        fname = os.path.join(self.args.save_dir, f"cizim_{datetime.now():%Y%m%d_%H%M%S_%f}"[:-3] + ".png")
        if cv2.imwrite(fname, img):
            self.notify(f"Kaydedildi: {os.path.basename(fname)}", (0, 230, 100))
            print("Kaydedildi:", fname)
        else:
            self.notify("Kaydetme basarisiz!", (0, 0, 255))

    # ── Video kaydi ──────────────────────────────────────────────────────
    def start_recording(self, shape):
        os.makedirs(self.args.save_dir, exist_ok=True)
        h, w = shape[:2]
        path = os.path.join(self.args.save_dir, f"kayit_{datetime.now():%Y%m%d_%H%M%S}.mp4")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), REC_FPS, (w, h))
        if not writer.isOpened():
            self.notify("Video kaydi baslatilamadi!", (0, 0, 255))
            return
        self.rec, self.rec_path = writer, path
        self.rec_start, self.rec_frames = time.perf_counter(), 0
        self.notify("Kayit basladi", (0, 0, 255))
        print("Kayit basladi:", path)

    def write_recording(self, frame, now):
        """Islenen FPS dalgalansa da video gercek hizda oynasin diye kareler
        zamana gore tekrarlanir / atlanir."""
        due = int((now - self.rec_start) * REC_FPS) + 1
        for _ in range(min(due - self.rec_frames, REC_FPS)):
            self.rec.write(frame)
        self.rec_frames = max(self.rec_frames, due)

    def stop_recording(self):
        if self.rec is None:
            return
        self.rec.release()
        self.rec = None
        secs = self.rec_frames / REC_FPS
        self.notify(f"Video kaydedildi ({secs:.0f} sn)", (0, 230, 100))
        print(f"Video kaydedildi ({secs:.1f} sn):", self.rec_path)

    def draw_rec_indicator(self, canvas, now):
        W = canvas.shape[1]
        secs = int(now - self.rec_start)
        if int(now * 2) % 2 == 0:   # yanip sonen nokta
            cv2.circle(canvas, (W - 120, 28), 8, (0, 0, 255), -1, cv2.LINE_AA)
        put_text(canvas, f"REC {secs // 60:02d}:{secs % 60:02d}", (W - 105, 35), 0.6, (0, 0, 255), 2)

    # ── Ayarlar ──────────────────────────────────────────────────────────
    def save_settings(self):
        cfg = dict(self.args.cfg)
        cfg.update(
            mode=self.mode if self.mode != MOUSE_MODE else self.prev_mode,
            palette=self.pal["name"], trail=self.trail_on, draw=self.draw_on,
            hud=self.hud_on, menu=self.menu_on, permanent=self.draw_layer.permanent,
            audio=self.audio.active, high_score=self.game.high_score)
        if str(self.args.camera).isdigit():      # video dosyasi yolu hatirlanmaz
            cfg["camera"] = str(self.args.camera)
        settings.save(cfg, self.args.config)

    # ── Ana dongu ────────────────────────────────────────────────────────
    def run(self):
        print("Hand FX basladi — Q / ESC ile cik.  (Ayarlar: python main.py --help)")
        self.pipe = FramePipeline(self.cap, self.detector, not self.args.no_mirror,
                                  threaded=not self.args.no_thread)
        try:
            while self.step():
                pass
        finally:
            self.pipe.stop()
            self.mouse.release()
            self.audio.stop()
            self.stop_recording()
            self.save_settings()
            self.cap.release()
            cv2.destroyAllWindows()
            self.detector.close()
            print("Kapatildi.")

    def step(self) -> bool:
        item = self.pipe.get()
        if item is None:
            print("[HATA] Kamera goruntusu alinamiyor!" if str(self.args.camera).isdigit()
                  else "Video sona erdi.")
            return False
        frame, hands = item
        now = time.perf_counter()
        dt, self.last_t = now - self.last_t, now
        if self.args.record and not self.recorded_once:   # --record
            self.recorded_once = True
            self.start_recording(frame.shape)
        self.boost = self.audio.update() if self.audio.active else 0.0
        self.glow.strength = GLOW_STRENGTH * (1 + 1.5 * self.boost)

        if self.acc is None or self.acc.shape != frame.shape:
            self.acc = np.zeros_like(frame)
        canvas = frame
        if self.mode == 5:
            cv2.convertScaleAbs(self.acc, self.acc, ACC_DECAY)
            cv2.add(canvas, self.acc, canvas)

        self.glow.begin(canvas.shape)
        self.menu.layout(canvas.shape)
        if self.mode in DRAW_MODES:
            self.draw_layer.purge(now)
            self.draw_layer.draw_to(canvas, self.glow, now)

        ordered = sorted(hands)                      # sabit sira: Left, Right
        fstates = {k: finger_states(hands[k][0]) for k in ordered}
        names = [gesture_name(fstates[k]) for k in ordered]
        actions = {}

        if self.mode in DRAW_MODES:
            for key in ordered:
                pts = hands[key][0]
                action = self.stab.update(key, classify_action(fstates[key])) if self.draw_on else "normal"
                if action == "draw" and self.menu_on and self.menu.covers(pts[8]):
                    action = "hover"                 # menunun ustunde cizim yapilmaz
                actions[key] = action
                if action == "draw":
                    self.handle_draw(canvas, key, pts, now)
                elif action == "hover":
                    self.handle_hover(canvas, key, pts, now)
                else:
                    self.stop_draw(key)
                    if action == "erase":
                        self.handle_erase(canvas, pts, now)
                    else:
                        self.render_effect(canvas, key, pts)
                self.push_trail(key, pts)

            normal = [hands[k][0] for k in ordered if actions[k] == "normal"]
            if self.mode == 1 and len(normal) >= 2:
                self.fx_beam_between(canvas, normal[0], normal[1])
            if self.mode == 6:
                self.energy.update(normal, now, dt, canvas.shape, self.boost)
                self.energy.draw(canvas, self.glow, self.pal["A"], self.pal["B"], now)

        elif self.mode == GAME_MODE:
            tips = [hands[k][0][8] for k in ordered]
            open_palm = any(sum(fstates[k]) == 5 for k in ordered)
            play_w = self.menu.x0 - 10 if self.menu_on else canvas.shape[1]
            self.game.update(tips, now, dt, canvas.shape, play_w, open_palm)
            self.game.draw(canvas, now)
            for t in tips:
                cv2.circle(canvas, t, 10, self.pal["draw"], 2, cv2.LINE_AA)
                cv2.circle(canvas, t, 3, (255, 255, 255), -1, cv2.LINE_AA)

        elif self.mode == MOUSE_MODE:
            key = "Right" if "Right" in hands else (ordered[0] if ordered else None)
            pts = hands[key][0] if key else None
            result = self.mouse.update(pts, canvas.shape, now)
            self.mouse.draw(canvas, pts, self.pal["A"])
            if result in ("exit", "failsafe"):
                if result == "failsafe":
                    self.notify("Fare kontrolu durduruldu", (0, 0, 255))
                    print("[UYARI]", self.mouse.error)
                self.set_mode(self.prev_mode, now)

        # Kaybolan ellerin durumunu temizle (yeniden gorununce sicrama olmasin)
        for d in (self.last_draw_pt, self.trails, self.ema):
            for key in list(d):
                if key not in hands:
                    del d[key]
        self.stab.forget_except(hands)

        self.glow.apply(canvas)
        self.render_particles(canvas)
        self.draw_erase_anim(canvas, now)
        clean = self.last_clean = canvas.copy()   # "S" / "V" ile HUD'suz kayit
        if self.rec is not None:
            self.write_recording(clean, now)

        fps = self.fps.tick()
        if self.menu_on:
            # Menu: cizim/yumruk disindaki jestlerde isaret parmagi ucuyla secilir
            tips = [hands[k][0][8] for k in ordered if sum(fstates[k][1:]) > 0]
            hit = self.menu.update(tips, now)
            active = {f"mode:{self.mode}"} | ({"permanent"} if self.draw_layer.permanent else set())
            self.menu.draw(canvas, now, active, self.pal["A"])
            if hit and not self.do_action(hit, now):
                return False
        if self.hud_on:
            self.draw_hud(canvas, fps, hands, actions, names, now)
        if self.rec is not None:
            self.draw_rec_indicator(canvas, now)
        self.draw_notifications(canvas, now)
        cv2.imshow(WINDOW, canvas)

        key = cv2.waitKey(1) & 0xFF
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return False
        action = KEYMAP.get(key)
        return self.do_action(action, now) if action else True


def main(argv=None):
    HandFX(parse_args(argv)).run()


if __name__ == "__main__":
    main()
