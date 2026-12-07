"""
Ortak yardimcilar — tum hand tracking scriptleri tarafindan kullanilir.

- Model dosyasini (script klasorune) guvenli sekilde indirir
- Kamera / HandLandmarker olusturur ve hatalari anlasilir sekilde raporlar
- Kesin artan (monotonic) MediaPipe zaman damgasi uretir
- Elleri kare indeksine degil, sag/sol etiketine gore takip eder
- Parmak acik/kapali tespiti, FPS sayaci, renk/mesafe yardimcilari
"""

from __future__ import annotations

import math
import os
import sys
import time
import urllib.request
from collections import deque

import cv2


def _guard_sounddevice():
    """
    MediaPipe import sirasinda sounddevice'i yukler. Ses sunucusu olmayan
    Linux'ta (sunucular, CI) bu import PortAudioError firlatir ve MediaPipe
    hic yuklenemez. Boyle durumda yerine bos bir modul koyariz: el takibi
    calisir, yalnizca mikrofon ozelligi (A) kullanilamaz.
    """
    try:
        import sounddevice  # noqa: F401
    except Exception as exc:
        import types
        reason = f"{exc.__class__.__name__}: {exc}"

        def _unavailable(*_a, **_k):
            raise OSError(f"sounddevice kullanilamiyor ({reason})")

        stub = types.ModuleType("sounddevice")
        stub.InputStream = _unavailable
        stub.UNAVAILABLE_REASON = reason
        sys.modules["sounddevice"] = stub


_guard_sounddevice()

import mediapipe as mp  # noqa: E402
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

# ─── Klasorler / model ──────────────────────────────────────────────────────
# PyInstaller ile .exe yapildiginda: gomulu dosyalar _MEIPASS'ta, kullanici
# verisi (kayitlar, config.json) .exe'nin yanindaki klasorde durur.
FROZEN       = getattr(sys, "frozen", False)
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
RESOURCE_DIR = getattr(sys, "_MEIPASS", BASE_DIR)
DATA_DIR     = os.path.dirname(os.path.abspath(sys.executable)) if FROZEN else BASE_DIR
MODEL_NAME   = "hand_landmarker.task"
_BUNDLED     = os.path.join(RESOURCE_DIR, MODEL_NAME)
MODEL_PATH   = _BUNDLED if os.path.exists(_BUNDLED) else os.path.join(DATA_DIR, MODEL_NAME)
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")

# ─── El iskeleti ────────────────────────────────────────────────────────────
TIPS = (4, 8, 12, 16, 20)
CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def ensure_model(path: str = MODEL_PATH) -> str:
    """Model yoksa indir. Yarim kalan indirme bozuk dosya birakmaz."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    print("Model indiriliyor (~7 MB)...")
    tmp = path + ".part"
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp)
        os.replace(tmp, path)
    except Exception as exc:  # ag hatasi vb.
        if os.path.exists(tmp):
            os.remove(tmp)
        sys.exit(f"[HATA] Model indirilemedi: {exc}\n"
                 f"Elle indirip su konuma koyabilirsin: {path}\n{MODEL_URL}")
    print("Model hazir.")
    return path


def create_landmarker(num_hands: int = 2, det_conf: float = 0.6,
                      presence_conf: float | None = None,
                      track_conf: float = 0.5):
    opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=ensure_model()),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=det_conf,
        min_hand_presence_confidence=det_conf if presence_conf is None else presence_conf,
        min_tracking_confidence=track_conf,
    )
    return mp_vision.HandLandmarker.create_from_options(opts)


def open_camera(index: int | str = 0, width: int = 1280, height: int = 720,
                fps: int = 60) -> cv2.VideoCapture:
    """
    Kamerayi (index) ya da video dosyasini (yol) ac.
    Windows'ta kamera icin DirectShow daha hizli acilir.
    """
    if isinstance(index, str):
        if index.isdigit():
            index = int(index)
        else:
            cap = cv2.VideoCapture(index)
            if not cap.isOpened():
                sys.exit(f"[HATA] Video dosyasi acilamadi: {index}")
            return cap
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f"[HATA] Kamera acilamadi (index={index}). "
                 "Baska bir uygulama kullaniyor olabilir.")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # gecikmeyi azaltir
    return cap


class Timestamp:
    """detect_for_video icin kesin artan milisaniye zaman damgasi."""

    def __init__(self):
        self._t0 = time.perf_counter()
        self._last = -1

    def next(self) -> int:
        ts = int((time.perf_counter() - self._t0) * 1000)
        if ts <= self._last:
            ts = self._last + 1
        self._last = ts
        return ts


class FPSCounter:
    def __init__(self, window: int = 30):
        self._buf = deque(maxlen=window)
        self._prev = time.perf_counter()

    def tick(self) -> float:
        now = time.perf_counter()
        dt = now - self._prev
        self._prev = now
        if dt > 0:
            self._buf.append(dt)
        return len(self._buf) / sum(self._buf) if self._buf else 0.0


def detect_hands(detector, frame_bgr, ts: Timestamp):
    """
    BGR kareyi isle; {el_kimligi: (piksel_noktalari, "Left"/"Right")} dondur.
    Kimlik sag/sol etiketidir — kare icindeki sira degistiginde cizgiler
    baska ele atlamaz.
    """
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    result = detector.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts.next())
    hands = {}
    for i, lm in enumerate(result.hand_landmarks):
        label = result.handedness[i][0].category_name if i < len(result.handedness) else "Hand"
        key = label if label not in hands else f"{label}{i}"
        hands[key] = ([(int(p.x * w), int(p.y * h)) for p in lm], label)
    return hands


# ─── Geometri / renk ────────────────────────────────────────────────────────
def dist(a, b) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def lerp_color(c1, c2, t: float):
    t = max(0.0, min(1.0, t))
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def clamp01(v, lo, hi) -> float:
    return max(0.0, min(1.0, (v - lo) / (hi - lo + 1e-6)))


def finger_states(pts):
    """
    [bas, isaret, orta, yuzuk, serce] (True = acik).
    Dondurulmus/egik elde de calismasi icin y-koordinati yerine bilege
    olan mesafeler karsilastirilir.
    """
    wrist = pts[0]
    # Bas parmak: ucu serce MCP'sinden IP ekleminden daha uzaksa acik
    thumb = dist(pts[4], pts[17]) > dist(pts[3], pts[17]) * 1.05 and \
        dist(pts[4], pts[5]) > dist(pts[0], pts[5]) * 0.35
    fingers = [dist(pts[t], wrist) > dist(pts[p], wrist) * 1.05
               for t, p in ((8, 6), (12, 10), (16, 14), (20, 18))]
    return [thumb] + fingers


class GestureStabilizer:
    """Son N karedeki jestlerin cogunlugunu dondurur — titresimi onler."""

    def __init__(self, window: int = 5):
        self.window = window
        self._bufs: dict = {}

    def update(self, key, raw: str) -> str:
        buf = self._bufs.setdefault(key, deque(maxlen=self.window))
        buf.append(raw)
        return max(set(buf), key=lambda g: (buf.count(g), g == raw))

    def forget_except(self, keys) -> None:
        for k in list(self._bufs):
            if k not in keys:
                del self._bufs[k]


def put_text(img, text, org, scale=0.6, color=(255, 255, 255), thick=1,
             font=cv2.FONT_HERSHEY_SIMPLEX):
    """OpenCV Hershey fontlari Turkce karakter cizemez — ASCII'ye cevir."""
    table = str.maketrans("çÇğĞıİöÖşŞüÜ", "cCgGiIoOsSuU")
    cv2.putText(img, text.translate(table), org, font, scale, color, thick, cv2.LINE_AA)
