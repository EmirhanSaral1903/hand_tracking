import os
import math
import time
import urllib.request
import random
from collections import deque, Counter
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

# ════════════════════════════════════════════════════════════
#  SİSTEM YAPILANDIRMASI
# ════════════════════════════════════════════════════════════
CAM_IDX    = 0
CAM_W      = 1280
CAM_H      = 720

MAX_HANDS  = 2
DET_CONF   = 0.75
TRACK_CONF = 0.65

# Çizim Dinamikleri
DRAW_LIFE  = 12.0
PEN_THICK_MAX = 8
PEN_THICK_MIN = 2
ERASE_R    = 60
MIN_DIST   = 2.0

# Fizik ve Render
SMOOTH_A   = 0.65
GLOW_R     = 10
BLUR_KER   = (15, 15)

MODEL_PATH = "hand_landmarker.task"
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")

PALETTES = [
    {"name":"Siber",   "A":(0,255,220), "B":(200,0,255), "tip":(0,200,255), "pen":(0,255,200)},
    {"name":"Ateş",    "A":(0,120,255), "B":(0,220,255), "tip":(0,80,255),  "pen":(0,160,255)},
    {"name":"Toksik",  "A":(0,230,60),  "B":(0,180,30),  "tip":(80,255,80), "pen":(0,240,60) },
    {"name":"Kozmik",  "A":(255,30,180),"B":(60,255,200),"tip":(200,0,255), "pen":(255,80,200)},
]

CONNS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]
TIPS = [4,8,12,16,20]

# ════════════════════════════════════════════════════════════
#  YARDIMCI FONKSİYONLAR
# ════════════════════════════════════════════════════════════

def dist2(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(bx-ax, by-ay)

def lerp_c(c1: tuple, c2: tuple, t: float) -> tuple:
    t = max(0.0, min(1.0, t))
    return (int(c1[0]+(c2[0]-c1[0])*t),
            int(c1[1]+(c2[1]-c1[1])*t),
            int(c1[2]+(c2[2]-c1[2])*t))

def ensure_model():
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

# ════════════════════════════════════════════════════════════
#  SINIFLAR
# ════════════════════════════════════════════════════════════

class Particle:
    __slots__ = ['x', 'y', 'vx', 'vy', 'life', 'color', 'size']
    
    def __init__(self, x: float, y: float, color: tuple):
        self.x = x
        self.y = y
        self.vx = random.uniform(-4, 4)
        self.vy = random.uniform(-4, 4)
        self.life = 1.0
        self.color = color
        self.size = random.randint(2, 6)

    def update(self) -> bool:
        self.x += self.vx
        self.y += self.vy
        self.life -= 0.04
        return self.life > 0

class EMA:
    def __init__(self, alpha=SMOOTH_A):
        self.alpha = alpha
        self.x = None
        self.y = None
        self.t = None

    def update(self, x: float, y: float, now: float) -> tuple[int, int, float]:
        if self.x is None:
            self.x, self.y, self.t = float(x), float(y), now
            return int(self.x), int(self.y), 0.0
        
        dt = max(0.001, now - self.t)
        dx, dy = x - self.x, y - self.y
        speed = math.hypot(dx, dy) / dt
        
        self.x = self.alpha*x + (1-self.alpha)*self.x
        self.y = self.alpha*y + (1-self.alpha)*self.y
        self.t = now
        return int(self.x), int(self.y), speed

    def reset(self):
        self.x = self.y = self.t = None

class DrawLayer:
    def __init__(self):
        self.segs = deque()

    def add(self, p1: tuple, p2: tuple, color: tuple, thickness: int):
        self.segs.append((*p1, *p2, *color, thickness, time.perf_counter()))

    def purge(self, now: float):
        while self.segs and now - self.segs[0][8] > DRAW_LIFE:
            self.segs.popleft()

    def clear(self):
        self.segs.clear()

    def erase_near(self, cx: int, cy: int):
        r2 = ERASE_R * ERASE_R
        self.segs = deque(
            s for s in self.segs 
            if ( ((s[0]+s[2])//2 - cx)**2 + ((s[1]+s[3])//2 - cy)**2 ) > r2
        )

    def render(self, canvas: np.ndarray, now: float):
        if not self.segs:
            return

        glow_layer = np.zeros_like(canvas)
        sharp_layer = np.zeros_like(canvas)

        for s in self.segs:
            x1, y1, x2, y2, r, g, b, thick, born = s
            fade = min(1.0, (DRAW_LIFE - (now - born)) / 2.0)
            if fade <= 0:
                continue
                
            col = (int(b*fade), int(g*fade), int(r*fade))
            cv2.line(glow_layer, (x1, y1), (x2, y2), col, thick + 6, cv2.LINE_AA)
            cv2.line(sharp_layer, (x1, y1), (x2, y2), col, thick, cv2.LINE_AA)

        # Optik parlama uygulaması
        glow_layer = cv2.GaussianBlur(glow_layer, BLUR_KER, 0)
        cv2.addWeighted(glow_layer, 1.2, canvas, 1.0, 0, canvas)
        
        mask = cv2.cvtColor(sharp_layer, cv2.COLOR_BGR2GRAY)
        np.copyto(canvas, sharp_layer, where=mask[:, :, None] > 0)

# ════════════════════════════════════════════════════════════
#  ANA MOTOR
# ════════════════════════════════════════════════════════════

class HandFX:
    def __init__(self):
        ensure_model()

        opts = mp_vision.HandLandmarkerOptions(
            base_options = mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode = mp_vision.RunningMode.VIDEO,
            num_hands    = MAX_HANDS,
            min_hand_detection_confidence = DET_CONF,
            min_hand_presence_confidence  = DET_CONF,
            min_tracking_confidence       = TRACK_CONF,
        )
        self.det = mp_vision.HandLandmarker.create_from_options(opts)

        self.cap = cv2.VideoCapture(CAM_IDX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self.cap.set(cv2.CAP_PROP_FPS, 60)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

        self.mode = 2
        self.pal_idx = 0
        self.layer = DrawLayer()
        self.ema = {}
        self.last_pt = {}
        self.g_buf = {}
        self.trails = {}
        self.particles = []
        self.acc = None
        self.fps_buf = deque(maxlen=30)
        self.t_prev = time.perf_counter()
        self.notifs = deque()
        self.erase_anims = []

    def pal(self):
        return PALETTES[self.pal_idx % len(PALETTES)]

    def classify(self, pts: list) -> str:
        pairs = [(8,6), (12,10), (16,14), (20,18)]
        open4 = [pts[tip][1] < pts[pip][1] for tip, pip in pairs]
        
        hand_sz = dist2(*pts[0], *pts[9]) + 1e-6
        thumb_open = dist2(*pts[4], *pts[2]) > hand_sz * 0.35

        if sum(open4) == 0:
            return "erase"
        if open4[0] and not open4[1] and not open4[2] and not open4[3]:
            return "draw"
        return "normal"

    def process_draw(self, idx: int, pt: tuple, p: dict, now: float) -> tuple:
        if idx not in self.ema: self.ema[idx] = EMA()
        
        sx, sy, speed = self.ema[idx].update(*pt, now)
        prev = self.last_pt.get(idx)
        
        # Hıza dayalı dinamik fırça kalınlığı hesaplaması
        target_thick = max(PEN_THICK_MIN, PEN_THICK_MAX - (speed * 0.005))
        thick = int(target_thick)

        if prev is not None:
            if MIN_DIST <= dist2(prev[0], prev[1], sx, sy) <= 150:
                self.layer.add(prev, (sx, sy), p["pen"], thick)
                
        self.last_pt[idx] = (sx, sy)
        return sx, sy

    def render_particles(self, cv: np.ndarray):
        alive = []
        for p in self.particles:
            if p.update():
                a = p.life
                c = (int(p.color[0]*a), int(p.color[1]*a), int(p.color[2]*a))
                cv2.circle(cv, (int(p.x), int(p.y)), p.size, c, -1, cv2.LINE_AA)
                alive.append(p)
        self.particles = alive

    def draw_hud(self, cv, fps, n_hands, mode_str, now):
        p = self.pal()
        cv2.putText(cv, f"FPS: {fps:.1f} | Mod: {mode_str} | Palet: {p['name']}", 
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 250, 200), 1, cv2.LINE_AA)

    def run(self):
        while True:
            ok, frame = self.cap.read()
            if not ok: break

            frame = cv2.flip(frame, 1)
            H, W = frame.shape[:2]
            now = time.perf_counter()
            timestamp_ms = int(now * 1000)

            if self.acc is None:
                self.acc = np.zeros((H, W, 3), np.uint8)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = self.det.detect_for_video(mp_img, timestamp_ms)
            
            pts_map = {i: [(int(l.x*W), int(l.y*H)) for l in lm] 
                       for i, lm in enumerate(res.hand_landmarks)}

            p = self.pal()
            canvas = frame.copy()

            if not pts_map:
                np.multiply(self.acc, 0.6, out=self.acc, casting="unsafe")
            
            cv2.add(canvas, self.acc, canvas)

            self.layer.purge(now)
            self.layer.render(canvas, now)
            
            active_ids = set(pts_map)

            for idx, pts in pts_map.items():
                g = self.classify(pts)

                if g == "draw":
                    sx, sy = self.process_draw(idx, pts[8], p, now)
                    cv2.circle(canvas, (sx, sy), 8, (255,255,255), -1)
                    cv2.circle(canvas, (sx, sy), 12, p["pen"], 2)
                    
                elif g == "erase":
                    self.last_pt.pop(idx, None)
                    cx, cy = (pts[0][0]+pts[9][0])//2, (pts[0][1]+pts[9][1])//2
                    self.layer.erase_near(cx, cy)
                    cv2.circle(canvas, (cx, cy), ERASE_R, (0, 0, 255), 2)
                    
                else:
                    self.last_pt.pop(idx, None)
                    
                    if self.mode in [1, 2]:
                        for a, b in CONNS:
                            cv2.line(canvas, pts[a], pts[b], p["A"], 2, cv2.LINE_AA)
                        for t in TIPS:
                            cv2.circle(canvas, pts[t], GLOW_R, p["tip"], -1)
                            # Parçacık üretimi
                            if random.random() > 0.4:
                                self.particles.append(Particle(pts[t][0], pts[t][1], p["tip"]))

                    if self.mode == 3:
                        for t in TIPS:
                            cv2.circle(self.acc, pts[t], int(GLOW_R*1.5), p["tip"], -1)
                            
            self.render_particles(canvas)

            # Temizlik
            for idx in list(self.last_pt):
                if idx not in active_ids:
                    self.last_pt.pop(idx, None)
                    if idx in self.ema: self.ema[idx].reset()

            dt = now - self.t_prev
            self.t_prev = now
            if dt > 0: self.fps_buf.append(1/dt)
            fps = sum(self.fps_buf)/len(self.fps_buf) if self.fps_buf else 0

            self.draw_hud(canvas, fps, len(pts_map), ["", "Iskelet", "Parlama+Ağ", "İz"][self.mode], now)

            cv2.imshow("Hand Tracking FX PRO", canvas)

            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord('q')): break
            elif k == ord('1'): self.mode = 1
            elif k == ord('2'): self.mode = 2
            elif k == ord('3'): self.mode = 3
            elif k == ord('r'): self.pal_idx += 1
            elif k == ord('c'): self.layer.clear()

        self.cap.release()
        cv2.destroyAllWindows()
        self.det.close()

if __name__ == "__main__":
    HandFX().run()