"""
Hand Tracking — İki El Arası Işın + Glow + FPS optimize
MediaPipe Tasks API (Python 3.10–3.14 uyumlu)
"""

import cv2
import numpy as np
import math
import time
import urllib.request
import os
import threading

# ─── Model ───────────────────────────────────────────────────────────────────
MODEL_PATH = "hand_landmarker.task"
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Model indiriliyor…")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Tamam.")

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import HandLandmarkerOptions, RunningMode
import mediapipe as mp

# ─── Sabitler ────────────────────────────────────────────────────────────────
TIPS = [4, 8, 12, 16, 20]

# El iskelet bağlantıları
CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]

# Parmak ucu çiftleri (aynı elde)
SAME_HAND_RAYS = [(4,8),(8,12),(12,16),(16,20),(4,20),(0,8),(0,12)]

# İki el arası bağlanacak nokta çiftleri (sol_idx, sağ_idx)
INTER_HAND_PAIRS = [
    (4, 4),   # baş parmak ucu ↔ baş parmak ucu
    (8, 8),   # işaret ↔ işaret
    (12,12),  # orta ↔ orta
    (16,16),  # yüzük ↔ yüzük
    (20,20),  # serçe ↔ serçe
    (4, 8),   # sol baş parmak ↔ sağ işaret
    (8, 4),   # sol işaret ↔ sağ baş parmak
    (0, 0),   # bilekler arası
]

PANEL_H = 100

# ─── FPS optimize blur önbellekli glow ───────────────────────────────────────
def glow_line(img, p1, p2, color, thick=2, k=15, alpha=0.5):
    """Hızlı glow: sadece bounding box kadar overlay."""
    x1,y1 = p1; x2,y2 = p2
    pad = k
    xmin = max(0, min(x1,x2)-pad); xmax = min(img.shape[1], max(x1,x2)+pad)
    ymin = max(0, min(y1,y2)-pad); ymax = min(img.shape[0], max(y1,y2)+pad)
    if xmax <= xmin or ymax <= ymin:
        cv2.line(img, p1, p2, color, thick)
        return
    roi = img[ymin:ymax, xmin:xmax]
    ov  = np.zeros_like(roi)
    lp1 = (x1-xmin, y1-ymin); lp2 = (x2-xmin, y2-ymin)
    cv2.line(ov, lp1, lp2, color, thick*4)
    blurred = cv2.GaussianBlur(ov, (k|1, k|1), 0)
    cv2.addWeighted(blurred, alpha, roi, 1.0, 0, roi)
    cv2.line(img, p1, p2, color, thick)

def glow_circle(img, c, r, color, k=11, alpha=0.7):
    """Hızlı glow circle."""
    cx,cy = c; pad = k+r
    xmin = max(0,cx-pad); xmax = min(img.shape[1],cx+pad)
    ymin = max(0,cy-pad); ymax = min(img.shape[0],cy+pad)
    if xmax<=xmin or ymax<=ymin:
        cv2.circle(img, c, r, color, -1)
        return
    roi = img[ymin:ymax, xmin:xmax]
    ov  = np.zeros_like(roi)
    cv2.circle(ov, (cx-xmin,cy-ymin), r+4, color, -1)
    cv2.addWeighted(cv2.GaussianBlur(ov,(k|1,k|1),0), alpha, roi, 1.0, 0, roi)
    cv2.circle(img, c, r, color, -1)

# ─── Gesture ─────────────────────────────────────────────────────────────────
def detect_gesture(lm, label):
    if len(lm) < 21: return "-"
    up = []
    up.append(1 if (lm[4][0] < lm[3][0]) == (label == "Right") else 0)
    for t in [8,12,16,20]:
        up.append(1 if lm[t][1] < lm[t-2][1] else 0)
    n = sum(up)
    if n==0: return "Fist"
    if n==5: return "Open Hand"
    if up[1] and n==1: return "Pointing"
    if up[1] and up[2] and n==2: return "Peace"
    if up[0] and n==1: return "Thumb Up"
    return f"Custom({n})"

# ─── Panel ───────────────────────────────────────────────────────────────────
def draw_panel(frame, fps, num_hands, gestures):
    h, w = frame.shape[:2]
    # Yarı saydam bant
    ov = frame.copy()
    cv2.rectangle(ov,(0,0),(w,PANEL_H),(5,5,15),-1)
    cv2.addWeighted(ov,0.6,frame,0.4,0,frame)
    cv2.line(frame,(0,PANEL_H),(w,PANEL_H),(30,200,255),1)

    DX = cv2.FONT_HERSHEY_DUPLEX
    SX = cv2.FONT_HERSHEY_SIMPLEX

    # FPS — renk: yeşil>30, sarı>15, kırmızı
    fc = (0,255,120) if fps>30 else (0,220,255) if fps>15 else (0,80,255)
    cv2.putText(frame,f"FPS  {fps:4.0f}",(18,42),DX,0.9,fc,2)

    hc = (60,255,120) if num_hands else (80,80,80)
    cv2.putText(frame,f"Hands  {num_hands}",(18,80),SX,0.75,hc,2)

    gs = "  |  ".join(gestures) if gestures else "-"
    cv2.putText(frame,f"Gesture  {gs}",(220,60),DX,0.8,(255,200,50),2)
    cv2.putText(frame,"Q = Quit",(w-160,35),SX,0.6,(80,80,100),1)

# ─── Ana uygulama ─────────────────────────────────────────────────────────────
def main():
    base_opts = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    opts = HandLandmarkerOptions(
        base_options=base_opts,
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.5,
    )
    detector = mp_vision.HandLandmarker.create_from_options(opts)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # buffer minimize → gecikme azalır

    prev = time.time()
    fps  = 0.0
    print("Basladi — Q veya ESC ile cik.")

    while True:
        ok, frame = cap.read()
        if not ok: break
        frame = cv2.flip(frame,1)
        h, w  = frame.shape[:2]

        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms  = int(time.time() * 1000)
        result = detector.detect_for_video(mp_img, ts_ms)

        all_lm   = []   # tüm ellerin landmark listesi
        gestures = []
        labels   = []

        if result.hand_landmarks:
            for i, hand_lm in enumerate(result.hand_landmarks):
                label = result.handedness[i][0].category_name
                lm = [(int(p.x*w), int(p.y*h)) for p in hand_lm]
                all_lm.append(lm)
                labels.append(label)

                # ── El iskeleti (turuncu glow) ──────────────────────────────
                for a,b in CONNECTIONS:
                    glow_line(frame, lm[a], lm[b], (255,90,20), thick=2, k=17, alpha=0.5)

                # ── Aynı el parmak ışınları (cyan→mor gradyan) ──────────────
                for a,b in SAME_HAND_RAYS:
                    d = math.dist(lm[a],lm[b])
                    t = max(0, min(1, d/300))
                    rc = (int(255*t), int(80+120*(1-t)), 255)
                    glow_line(frame, lm[a], lm[b], rc, thick=1, k=21, alpha=0.45)

                # ── Eklem noktaları ─────────────────────────────────────────
                for j,pt in enumerate(lm):
                    col = (50,50,255) if j in TIPS else (30,200,255)
                    glow_circle(frame, pt, 5 if j in TIPS else 4, col, k=13)

                gestures.append(detect_gesture(lm, label))

        # ── İKİ EL ARASI IŞINLAR ─────────────────────────────────────────────
        if len(all_lm) == 2:
            lm0, lm1 = all_lm[0], all_lm[1]
            for ai, bi in INTER_HAND_PAIRS:
                pa, pb = lm0[ai], lm1[bi]
                d = math.dist(pa, pb)
                # Mesafeye göre renk: yakın=beyaza yakın, uzak=magenta
                t = max(0, min(1, d / 600))
                rc = (int(200+55*t), int(50*(1-t)), int(200+55*(1-t)))
                # Kalınlık da mesafeye göre değişsin
                tk = max(1, int(3*(1-t)+1))
                glow_line(frame, pa, pb, rc, thick=tk, k=25, alpha=0.5)

            # Bilekler arası ekstra kalın ana ışın
            glow_line(frame, lm0[0], lm1[0], (180,0,255), thick=2, k=31, alpha=0.55)

        # ── FPS ──────────────────────────────────────────────────────────────
        now  = time.time()
        fps  = 0.8*fps + 0.2*(1.0/max(now-prev,1e-6))   # smooth
        prev = now

        draw_panel(frame, fps, len(all_lm), gestures)
        cv2.imshow("Hand Tracker", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("Kapatildi.")

if __name__ == "__main__":
    main()
