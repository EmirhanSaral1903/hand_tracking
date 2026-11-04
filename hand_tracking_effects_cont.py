
import os, math, time, urllib.request
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

# ═══════════════════════════════════════════════════════════════════════════
#  AYARLAR
# ═══════════════════════════════════════════════════════════════════════════
CAM_IDX        = 0
CAM_W, CAM_H   = 1280, 720
TARGET_FPS     = 60

MAX_HANDS      = 2
DET_CONF       = 0.65
TRACK_CONF     = 0.55

TRAIL_LEN      = 18
TRAIL_FADE     = 0.72
GLOW_R         = 14

# ─── Yazı modu ──────────────────────────────────────────────────────────────
DRAW_LIFETIME  = 15.0   # saniye — çizgi ekranda ne kadar kalır
DRAW_THICK     = 4      # Çizgi kalınlığı (piksel)
ERASE_RADIUS   = 60     # Yumruk silgi yarıçapı (piksel)
MIN_DRAW_DIST  = 4      # Nokta atlamayı önlemek için min hareket (piksel)

# Parmak "tek açık" eşiği
ONE_FINGER_SPAN_MAX = 0.35  # span bu değerin altındaysa tek parmak sayılır
FIST_SPAN_MAX       = 0.20  # span bu değerin altındaysa yumruk sayılır

MODEL_PATH     = "hand_landmarker.task"
MODEL_URL      = ("https://storage.googleapis.com/mediapipe-models/"
                  "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")

# ─── Renk paletleri (BGR) ───────────────────────────────────────────────────
PALETTES = [
    {"name": "Neon",   "A": (0,255,220),  "B": (200,0,255),  "tip": (0,200,255),  "draw": (0,255,220) },
    {"name": "Gunes",  "A": (0,100,255),  "B": (0,220,255),  "tip": (0,60,255),   "draw": (0,150,255) },
    {"name": "Matrix", "A": (0,230,60),   "B": (0,180,30),   "tip": (80,255,80),  "draw": (0,240,60)  },
    {"name": "Plazma", "A": (255,30,180), "B": (60,255,200), "tip": (200,0,255),  "draw": (255,60,200)},
]

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]
TIPS = [4, 8, 12, 16, 20]


# ═══════════════════════════════════════════════════════════════════════════
#  YARDIMCILAR
# ═══════════════════════════════════════════════════════════════════════════

def dist(a, b):
    return math.hypot(b[0]-a[0], b[1]-a[1])

def lerp(c1, c2, t):
    t = max(0.0, min(1.0, t))
    return (int(c1[0]+(c2[0]-c1[0])*t),
            int(c1[1]+(c2[1]-c1[1])*t),
            int(c1[2]+(c2[2]-c1[2])*t))

def clamp01(v, lo, hi):
    return max(0.0, min(1.0, (v-lo)/(hi-lo+1e-6)))

def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("  Model indiriliyor (~6 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("  Model hazir.")


# ═══════════════════════════════════════════════════════════════════════════
#  ÇİZİM PRİMİTİFLERİ
# ═══════════════════════════════════════════════════════════════════════════

def glow_circle(canvas, center, r, color, layers=3):
    ov = np.zeros_like(canvas)
    for i in range(layers, 0, -1):
        cv2.circle(ov, center, r * i, color, -1, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.25, canvas, 1.0, 0, canvas)
    cv2.circle(canvas, center, max(2, r//3), (255,255,255), -1, cv2.LINE_AA)

def glow_line(canvas, p1, p2, color, thick=2):
    ov = np.zeros_like(canvas)
    cv2.line(ov, p1, p2, color, thick*4, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.18, canvas, 1.0, 0, canvas)
    cv2.line(canvas, p1, p2, color, thick, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════════════════
#  GESTURE DETECTOR  —  parmak açıklığını analiz et
# ═══════════════════════════════════════════════════════════════════════════

def finger_states(pts):
    """
    Her parmağın açık/kapalı olduğunu belirle.
    Dönüş: [bas, isaret, orta, yuzuk, serce]  (True=açık)
    MCP (eklem 5,9,13,17) ile TIP (8,12,16,20) mesafesini
    bileğe (0) göre karşılaştırır.
    """
    wrist = pts[0]
    # Baş parmak: özel eksen (soldan sağa kaçış)
    thumb  = dist(pts[4], pts[2]) > dist(pts[3], pts[2]) * 0.8
    # Diğer dört parmak: tip bileğe yakın mı?
    fingers = []
    tips_i   = [8, 12, 16, 20]
    pips_i   = [6, 10, 14, 18]
    mcps_i   = [5,  9, 13, 17]
    for tip_i, pip_i, mcp_i in zip(tips_i, pips_i, mcps_i):
        tip_dist = dist(pts[tip_i], wrist)
        mcp_dist = dist(pts[mcp_i], wrist)
        fingers.append(tip_dist > mcp_dist * 1.1)
    return [thumb] + fingers  # [bas, isaret, orta, yuzuk, serce]


def classify_gesture(pts):
    """
    Üç jest sınıfı döner:
      'draw'   → yalnızca işaret parmağı açık (tek parmak)
      'erase'  → yumruk (0 veya yalnızca baş parmak açık)
      'normal' → diğer
    """
    fs = finger_states(pts)
    n_open = sum(fs)

    # Yumruk: 0 ya da sadece baş parmak açık
    if n_open == 0 or (n_open == 1 and fs[0]):
        return "erase"

    # Tek işaret: yalnızca işaret açık (baş parmak opsiyonel)
    if fs[1] and not fs[2] and not fs[3] and not fs[4]:
        return "draw"

    return "normal"


# ═══════════════════════════════════════════════════════════════════════════
#  ÇİZİ KATMANI  —  segmentleri zamanlı saklar, otomatik siler
# ═══════════════════════════════════════════════════════════════════════════

class DrawLayer:
    """
    Her çizgi segmenti (p1, p2, color, born_time) olarak saklanır.
    DRAW_LIFETIME saniye geçince otomatik silinir.
    """
    def __init__(self):
        # deque of [p1, p2, color, born_time]
        self.segments: deque = deque()

    def add(self, p1, p2, color):
        self.segments.append((p1, p2, color, time.perf_counter()))

    def purge(self):
        """Süresi dolmuş segmentleri temizle."""
        now = time.perf_counter()
        while self.segments and (now - self.segments[0][3]) > DRAW_LIFETIME:
            self.segments.popleft()

    def erase_near(self, center, radius):
        """Belirli bir noktanın yakınındaki segmentleri sil (silgi)."""
        cx, cy = center
        kept = deque()
        for seg in self.segments:
            p1, p2, color, t = seg
            # Segmentin orta noktasına olan mesafeye bak
            mx = (p1[0]+p2[0])//2
            my = (p1[1]+p2[1])//2
            if math.hypot(mx-cx, my-cy) > radius:
                kept.append(seg)
        self.segments = kept

    def clear(self):
        self.segments.clear()

    def draw_to(self, canvas):
        """Tüm geçerli segmentleri canvas'a çiz, solma efektiyle."""
        now = time.perf_counter()
        for p1, p2, color, born in self.segments:
            age   = now - born
            # Son 3 saniyede solmaya başlar
            fade  = clamp01(DRAW_LIFETIME - age, 0, 3.0) / 3.0
            alpha = max(0.1, fade)
            c     = lerp((0,0,0), color, alpha)
            # Parlayan çizgi
            ov = np.zeros_like(canvas)
            cv2.line(ov, p1, p2, c, DRAW_THICK+4, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.15 * alpha, canvas, 1.0, 0, canvas)
            cv2.line(canvas, p1, p2, c, DRAW_THICK, cv2.LINE_AA)

    def count(self):
        return len(self.segments)


# ═══════════════════════════════════════════════════════════════════════════
#  ANA SINIF
# ═══════════════════════════════════════════════════════════════════════════

class HandFX:

    def __init__(self):
        ensure_model()

        opts = mp_vision.HandLandmarkerOptions(
            base_options   = mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode   = mp_vision.RunningMode.VIDEO,
            num_hands      = MAX_HANDS,
            min_hand_detection_confidence = DET_CONF,
            min_hand_presence_confidence  = DET_CONF,
            min_tracking_confidence       = TRACK_CONF,
        )
        self.detector  = mp_vision.HandLandmarker.create_from_options(opts)
        self.ts_ms     = 0

        self.cap = cv2.VideoCapture(CAM_IDX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self.cap.set(cv2.CAP_PROP_FPS,          TARGET_FPS)

        # Efekt durumu
        self.mode      = 2
        self.trail_on  = True
        self.pal_idx   = 0

        # İz kuyruğu
        self.trails: dict = {}

        # FPS
        self.fps_buf   = deque(maxlen=20)
        self.t_prev    = time.perf_counter()

        # Birikimli iz canvas (mode 3)
        self.acc_canvas = None

        # ── Yazı / çizim sistemi ─────────────────────────────────────────
        self.draw_layer   = DrawLayer()           # Kalıcı çizim katmanı
        self.last_draw_pt = {}                    # {hand_idx: (x,y)}  son çizim noktası
        self.gesture_state= {}                    # {hand_idx: str}    son jest
        # Jesti stabilize etmek için küçük buffer (titreşimi önler)
        self.gesture_buf  = {}                    # {hand_idx: deque[str]}

        # Silgi animasyonu
        self.erase_anim   = []                    # [(center, radius, born_time)]

        # Durum göstergesi bildirimleri
        self.notifications = deque()              # [(text, color, born_time)]

    # ── Palette ──────────────────────────────────────────────────────────
    def palette(self):
        return PALETTES[self.pal_idx % len(PALETTES)]

    # ── Eklem noktaları ──────────────────────────────────────────────────
    def landmarks_px(self, result, shape):
        H, W = shape[:2]
        pts, side = {}, {}
        for i, lm_list in enumerate(result.hand_landmarks):
            pts[i]  = [(int(l.x*W), int(l.y*H)) for l in lm_list]
        for i, hd in enumerate(result.handedness):
            side[i] = hd[0].category_name
        return pts, side

    # ── Gesture buffer (stabilizasyon) ───────────────────────────────────
    def stable_gesture(self, idx, raw):
        """
        Son 5 karedeki jestlerin çoğunluğunu döner — titreşimi önler.
        """
        if idx not in self.gesture_buf:
            self.gesture_buf[idx] = deque(maxlen=5)
        self.gesture_buf[idx].append(raw)
        buf = self.gesture_buf[idx]
        # En sık görülen jesti bul
        from collections import Counter
        return Counter(buf).most_common(1)[0][0]

    # ── Eski gesture() sadeleştirildi, artık classify kullanılıyor ───────
    def gesture_params(self, pts):
        hand_sz = dist(pts[0], pts[9]) + 1e-6
        pinch   = 1.0 - clamp01(dist(pts[4], pts[8]), 15, hand_sz * 1.4)
        palm_c  = ((pts[0][0]+pts[5][0]+pts[17][0])//3,
                   (pts[0][1]+pts[5][1]+pts[17][1])//3)
        span    = clamp01(sum(dist(palm_c, pts[t]) for t in TIPS)/len(TIPS),
                          25, hand_sz * 2.0)
        return pinch, span

    # ── Çizim efektleri ──────────────────────────────────────────────────
    def draw_skeleton(self, canvas, pts, pal):
        n = len(CONNECTIONS)
        for i,(a,b) in enumerate(CONNECTIONS):
            c = lerp(pal["A"], pal["B"], i/n)
            glow_line(canvas, pts[a], pts[b], c)
        for i, pt in enumerate(pts):
            if i in TIPS:
                glow_circle(canvas, pt, GLOW_R, pal["tip"], 3)
            else:
                cv2.circle(canvas, pt, 4, pal["A"], -1, cv2.LINE_AA)
                cv2.circle(canvas, pt, 4, (255,255,255), 1, cv2.LINE_AA)

    def draw_tip_web(self, canvas, pts, pinch, pal):
        tips = [pts[i] for i in TIPS]
        ov   = np.zeros_like(canvas)
        for i in range(len(tips)):
            for j in range(i+1, len(tips)):
                d     = dist(tips[i], tips[j])
                alpha = max(0.0, 1 - d/380.0)
                if alpha < 0.04: continue
                c     = lerp(pal["A"], pal["B"], pinch)
                thick = max(1, int(3 * alpha * (1+pinch)))
                cv2.line(ov, tips[i], tips[j], c, thick, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.7, canvas, 1.0, 0, canvas)

    def draw_pinch_bridge(self, canvas, pts, pinch, pal):
        if pinch < 0.05: return
        p1, p2 = pts[4], pts[8]
        c     = lerp(pal["A"], (255,255,255), pinch)
        thick = max(1, int(5*pinch))
        glow_line(canvas, p1, p2, c, thick)
        if pinch > 0.45:
            mid = ((p1[0]+p2[0])//2, (p1[1]+p2[1])//2)
            glow_circle(canvas, mid, int(GLOW_R*pinch*1.4), c, 3)

    def push_trail(self, idx, pts):
        if idx not in self.trails:
            self.trails[idx] = {t: deque(maxlen=TRAIL_LEN) for t in TIPS}
        for t in TIPS:
            self.trails[idx][t].append(pts[t])

    def draw_trail(self, canvas, idx, pal):
        if idx not in self.trails: return
        ov = np.zeros_like(canvas)
        for t in TIPS:
            hist = list(self.trails[idx][t])
            n    = len(hist)
            for k in range(1, n):
                alpha = (k/n)**1.6
                c     = lerp((10,10,10), pal["tip"], k/n)
                thick = max(1, int(4*alpha))
                cv2.line(ov, hist[k-1], hist[k], c, thick, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.55, canvas, 1.0, 0, canvas)

    # ── Yazı modu: işaret parmağı ucu ile çiz ────────────────────────────
    def handle_draw(self, idx, pts, pal):
        """İşaret parmağı ucu (8) ile draw_layer'a yeni segment ekle."""
        tip = pts[8]
        if idx in self.last_draw_pt:
            prev = self.last_draw_pt[idx]
            if dist(prev, tip) >= MIN_DRAW_DIST:
                self.draw_layer.add(prev, tip, pal["draw"])
        self.last_draw_pt[idx] = tip

    def stop_draw(self, idx):
        """Çizim kesilince son noktayı sıfırla (kopuk segment oluşmaz)."""
        self.last_draw_pt.pop(idx, None)

    # ── Silgi işlemi ─────────────────────────────────────────────────────
    def handle_erase(self, pts):
        """Yumruk merkezi etrafındaki segmentleri sil."""
        palm_c = ((pts[0][0]+pts[9][0])//2, (pts[0][1]+pts[9][1])//2)
        self.draw_layer.erase_near(palm_c, ERASE_RADIUS)
        # Silgi animasyonu ekle
        self.erase_anim.append((palm_c, ERASE_RADIUS, time.perf_counter()))

    # ── Silgi halkası animasyonu ──────────────────────────────────────────
    def draw_erase_anim(self, canvas):
        now = time.perf_counter()
        alive = []
        for center, r, born in self.erase_anim:
            age = now - born
            if age > 0.4: continue
            alpha = 1.0 - age / 0.4
            color = lerp((0,0,0), (0,60,255), alpha)
            thick = max(1, int(3*alpha))
            cv2.circle(canvas, center, int(r*(1+age*2)), color, thick, cv2.LINE_AA)
            alive.append((center, r, born))
        self.erase_anim = alive

    # ── Yazı modu imleci ─────────────────────────────────────────────────
    def draw_cursor(self, canvas, pts, pal):
        """İşaret parmağı ucuna parlayan imleç çiz."""
        tip = pts[8]
        # Dış halka (nabız gibi titrer)
        t   = time.perf_counter()
        pulse = int(GLOW_R + 6 * abs(math.sin(t * 5)))
        cv2.circle(canvas, tip, pulse, pal["draw"], 2, cv2.LINE_AA)
        # İç nokta
        cv2.circle(canvas, tip, 5, (255,255,255), -1, cv2.LINE_AA)
        cv2.circle(canvas, tip, 5, pal["draw"], 2, cv2.LINE_AA)

    # ── Yumruk göstergesi ─────────────────────────────────────────────────
    def draw_fist_indicator(self, canvas, pts, pal):
        """Yumruk durumunda avuç üstüne 'SİL' göster."""
        palm_c = ((pts[0][0]+pts[9][0])//2, (pts[0][1]+pts[9][1])//2)
        cv2.circle(canvas, palm_c, ERASE_RADIUS, (0,60,255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "SIL", (palm_c[0]-18, palm_c[1]+6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,120,255), 2, cv2.LINE_AA)

    # ── Bildirimler ────────────────────────────────────────────────────────
    def notify(self, text, color=(0,230,200)):
        self.notifications.append((text, color, time.perf_counter()))

    def draw_notifications(self, canvas):
        H, W = canvas.shape[:2]
        now  = time.perf_counter()
        alive = deque()
        y = H // 2 - 40
        for text, color, born in self.notifications:
            age = now - born
            if age > 2.0: continue
            alpha = 1.0 - max(0, age-1.4)/0.6
            c = lerp((0,0,0), color, alpha)
            cv2.putText(canvas, text, (W//2 - len(text)*9, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2, cv2.LINE_AA)
            y += 36
            alive.append((text, color, born))
        self.notifications = alive

    # ── HUD ────────────────────────────────────────────────────────────────
    def draw_hud(self, canvas, fps, n_hands, gesture_map, pts_map, side_map):
        H, W = canvas.shape[:2]
        pal  = self.palette()

        # ── Sol üst panel ─────────────────────────────────────────────────
        cv2.rectangle(canvas, (8,8), (260, 185), (8,8,12), -1)
        cv2.rectangle(canvas, (8,8), (260, 185), (60,90,110), 1)

        mode_names = {1:"Iskelet", 2:"Parlama", 3:"Iz Birakma"}
        lines = [
            (f"FPS  {fps:5.1f}",                        (0,230,200)),
            (f"Mod  {mode_names[self.mode]} [1/2/3]",   (180,210,255)),
            (f"Palet  {pal['name']} [R]",                (180,210,255)),
            (f"Cizim  {self.draw_layer.count()} seg",    (180,210,255)),
            (f"Eller  {n_hands}",                        (180,210,255)),
            (f"C:Temizle  S:Kaydet",                     (120,160,200)),
        ]
        for i,(text,col) in enumerate(lines):
            cv2.putText(canvas, text, (18, 35+i*27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA)

        # ── Gesture rozeti (her el için) ───────────────────────────────────
        GESTURE_LABELS = {
            "draw":   ("YAZI",  (0,255,180)),
            "erase":  ("SILGI", (0,80,255)),
            "normal": ("EFEKT", (180,210,255)),
        }
        for idx, pts in pts_map.items():
            g    = gesture_map.get(idx, "normal")
            lbl, col = GESTURE_LABELS[g]
            wx, wy   = pts[0]
            # Rozetin arka planı
            tw = len(lbl)*12 + 16
            cv2.rectangle(canvas, (wx-tw//2, wy+22), (wx+tw//2, wy+46), (10,10,15), -1)
            cv2.rectangle(canvas, (wx-tw//2, wy+22), (wx+tw//2, wy+46), col, 1)
            cv2.putText(canvas, lbl, (wx-tw//2+8, wy+41),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)
            # El tarafı
            side = side_map.get(idx, "?")
            cv2.putText(canvas, side[0], (wx-6, wy+18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160,160,220), 1, cv2.LINE_AA)

        # ── Alt yardım şeridi ─────────────────────────────────────────────
        hint = "Q/ESC:Cikis | 1-2-3:Mod | R:Palet | C:Temizle | S:Kaydet"
        cv2.putText(canvas, hint, (W//2-280, H-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80,110,130), 1, cv2.LINE_AA)

        # ── Zamanlayıcı çubuğu: en eski segmentin ne kadar kaldığı ───────
        if self.draw_layer.segments:
            oldest_age = time.perf_counter() - self.draw_layer.segments[0][3]
            ratio      = max(0.0, 1.0 - oldest_age / DRAW_LIFETIME)
            bar_w      = int((W - 20) * ratio)
            # Renk: yeşil→sarı→kırmızı
            bar_col    = lerp((0,60,255), (0,230,100), ratio)
            cv2.rectangle(canvas, (10, H-28), (10+bar_w, H-22), bar_col, -1)
            cv2.rectangle(canvas, (10, H-28), (W-10,    H-22), (50,60,80), 1)
            cv2.putText(canvas, f"{DRAW_LIFETIME - oldest_age:.0f}s",
                        (W-45, H-22), cv2.FONT_HERSHEY_SIMPLEX, 0.38, bar_col, 1)

    # ── Ana Döngü ──────────────────────────────────────────────────────────
    def run(self):
        print("=" * 58)
        print("  El Takip + Yazi Sistemi hazir — kamera aciliyor...")
        print("  Tek parmak → YAZI  |  Yumruk → SILGI  |  Acik el → EFEKT")
        print("  Q / ESC ile cikabilirsin.")
        print("=" * 58)

        while True:
            ok, frame = self.cap.read()
            if not ok:
                print("[HATA] Kamera goruntusu alinamiyor!")
                break

            frame = cv2.flip(frame, 1)
            H, W  = frame.shape[:2]

            if self.acc_canvas is None:
                self.acc_canvas = np.zeros_like(frame)

            # ── MediaPipe ─────────────────────────────────────────────────
            rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img    = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            self.ts_ms += 30
            result    = self.detector.detect_for_video(mp_img, self.ts_ms)

            pts_map, side_map = self.landmarks_px(result, frame.shape)
            pal = self.palette()

            # ── Canvas hazırla ────────────────────────────────────────────
            if self.mode == 3:
                self.acc_canvas = (self.acc_canvas * TRAIL_FADE).astype(np.uint8)
                canvas = self.acc_canvas.copy()
            else:
                canvas = frame.copy()
                if self.trail_on:
                    self.acc_canvas = (self.acc_canvas * 0.6).astype(np.uint8)
                    cv2.add(canvas, self.acc_canvas, canvas)

            # ── Süresi dolmuş çizimleri temizle ──────────────────────────
            self.draw_layer.purge()

            # ── Kalıcı çizim katmanını canvas üstüne uygula ───────────────
            self.draw_layer.draw_to(canvas)

            # ── Her el için gesture + efekt ───────────────────────────────
            gesture_map = {}
            active_ids  = set(pts_map.keys())

            for idx, pts in pts_map.items():
                raw_g  = classify_gesture(pts)
                g      = self.stable_gesture(idx, raw_g)
                gesture_map[idx] = g
                pinch, span = self.gesture_params(pts)

                # ── Jest: Yazı modu ──────────────────────────────────────
                if g == "draw":
                    self.handle_draw(idx, pts, pal)
                    self.draw_cursor(canvas, pts, pal)
                    # Hafif iskelet (yalnızca işaret parmağı bağlantısı)
                    for a,b in [(0,5),(5,6),(6,7),(7,8)]:
                        glow_line(canvas, pts[a], pts[b], pal["A"], 1)

                # ── Jest: Silgi (yumruk) ─────────────────────────────────
                elif g == "erase":
                    self.stop_draw(idx)
                    self.handle_erase(pts)
                    self.draw_fist_indicator(canvas, pts, pal)

                # ── Jest: Normal efekt modu ──────────────────────────────
                else:
                    self.stop_draw(idx)

                    if self.mode == 1:
                        self.draw_skeleton(canvas, pts, pal)

                    elif self.mode == 2:
                        self.draw_skeleton(canvas, pts, pal)
                        self.draw_tip_web(canvas, pts, pinch, pal)
                        self.draw_pinch_bridge(canvas, pts, pinch, pal)

                    elif self.mode == 3:
                        for t in TIPS:
                            r = int(GLOW_R * (1.0 + span * 0.6))
                            glow_circle(canvas, pts[t], r, pal["tip"], 4)
                        self.draw_tip_web(canvas, pts, pinch, pal)
                        self.acc_canvas = canvas.copy()

                    if self.trail_on and self.mode != 3:
                        self.draw_trail(canvas, idx, pal)
                        tmp = np.zeros_like(frame)
                        self.draw_trail(tmp, idx, pal)
                        cv2.add(self.acc_canvas, tmp, self.acc_canvas)

                self.push_trail(idx, pts)

            # El kaybolduğunda çizim noktasını sıfırla
            for idx in list(self.last_draw_pt.keys()):
                if idx not in active_ids:
                    self.stop_draw(idx)

            # ── Silgi animasyonu ───────────────────────────────────────────
            self.draw_erase_anim(canvas)

            # ── FPS ───────────────────────────────────────────────────────
            now = time.perf_counter()
            dt  = now - self.t_prev
            self.t_prev = now
            if dt > 0:
                self.fps_buf.append(1.0/dt)
            fps = sum(self.fps_buf)/len(self.fps_buf) if self.fps_buf else 0

            # ── HUD + Bildirimler ──────────────────────────────────────────
            self.draw_hud(canvas, fps, len(pts_map), gesture_map, pts_map, side_map)
            self.draw_notifications(canvas)

            cv2.imshow("Hand FX", canvas)

            # ── Klavye ────────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("1"):
                self.mode = 1; self.notify("Mod: Iskelet", (0,200,180))
            elif key == ord("2"):
                self.mode = 2; self.notify("Mod: Parlama", (0,200,255))
            elif key == ord("3"):
                self.mode = 3; self.notify("Mod: Iz Birakma", (80,255,80))
            elif key == ord("r"):
                self.pal_idx += 1
                self.notify(f"Palet: {self.palette()['name']}", (200,150,255))
            elif key == ord("c"):
                self.draw_layer.clear()
                self.notify("Cizim temizlendi!", (0,100,255))
            elif key == ord("s"):
                fname = f"cizim_{datetime.now().strftime('%H%M%S')}.png"
                cv2.imwrite(fname, canvas)
                self.notify(f"Kaydedildi: {fname}", (0,230,100))

        self.cap.release()
        cv2.destroyAllWindows()
        self.detector.close()
        print("Program kapatildi.")


# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    HandFX().run()
