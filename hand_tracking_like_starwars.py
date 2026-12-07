"""
Hand Tracking — Iki El Arasi Isin + Glow
MediaPipe Tasks API

Kontroller:  Q / ESC = cikis
"""

import math

import cv2
import numpy as np

from hand_common import (CONNECTIONS, TIPS, FPSCounter, Timestamp, create_landmarker,
                         detect_hands, finger_states, open_camera, put_text)

# Ayni eldeki parmak ucu isinlari
SAME_HAND_RAYS = ((4, 8), (8, 12), (12, 16), (16, 20), (4, 20), (0, 8), (0, 12))

# Iki el arasi baglanacak nokta ciftleri (el_a_idx, el_b_idx)
INTER_HAND_PAIRS = ((4, 4), (8, 8), (12, 12), (16, 16), (20, 20), (4, 8), (8, 4))

PANEL_H = 100
GLOW_STRENGTH = 0.9
GLOW_KERNEL = 15   # yari cozunurlukte uygulanir (~30 px tam cozunurlukte)


class GlowLayer:
    """
    Tum parlayan sekiller tek bir katmana cizilir, kare basina yalnizca
    BIR kez (yari cozunurlukte) bulaniklastirilir. Eskiden her cizgi icin
    ayri GaussianBlur calisiyordu (el basina ~50 blur).
    """

    def __init__(self):
        self.layer = None

    def begin(self, shape):
        if self.layer is None or self.layer.shape != shape:
            self.layer = np.zeros(shape, np.uint8)
        else:
            self.layer.fill(0)

    def line(self, img, p1, p2, color, thick=2, glow_thick=None):
        cv2.line(self.layer, p1, p2, color, glow_thick or thick * 4, cv2.LINE_AA)
        cv2.line(img, p1, p2, color, thick, cv2.LINE_AA)

    def circle(self, img, c, r, color):
        cv2.circle(self.layer, c, r + 5, color, -1, cv2.LINE_AA)
        cv2.circle(img, c, r, color, -1, cv2.LINE_AA)

    def apply(self, img):
        h, w = img.shape[:2]
        small = cv2.resize(self.layer, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (GLOW_KERNEL, GLOW_KERNEL), 0)
        glow = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(glow, GLOW_STRENGTH, img, 1.0, 0, img)


def detect_gesture(pts):
    up = finger_states(pts)
    n = sum(up)
    if n == 0:
        return "Fist"
    if n == 5:
        return "Open Hand"
    if up[1] and n == 1:
        return "Pointing"
    if up[1] and up[2] and n == 2:
        return "Peace"
    if up[0] and n == 1:
        return "Thumb Up"
    if up[1] and up[4] and n == 2:
        return "Rock"
    return f"Custom({n})"


def draw_panel(frame, fps, num_hands, gestures):
    h, w = frame.shape[:2]
    band = frame[:PANEL_H]
    cv2.addWeighted(band, 0.4, np.full_like(band, (5, 5, 15)), 0.6, 0, band)
    cv2.line(frame, (0, PANEL_H), (w, PANEL_H), (30, 200, 255), 1)

    dx = cv2.FONT_HERSHEY_DUPLEX
    fc = (0, 255, 120) if fps > 30 else (0, 220, 255) if fps > 15 else (0, 80, 255)
    put_text(frame, f"FPS  {fps:4.0f}", (18, 42), 0.9, fc, 2, dx)
    hc = (60, 255, 120) if num_hands else (80, 80, 80)
    put_text(frame, f"Hands  {num_hands}", (18, 80), 0.75, hc, 2)
    gs = "  |  ".join(gestures) if gestures else "-"
    put_text(frame, f"Gesture  {gs}", (220, 60), 0.8, (255, 200, 50), 2, dx)
    put_text(frame, "Q / ESC = Quit", (w - 190, 35), 0.6, (120, 120, 140), 1)


def render_hand(frame, glow, pts):
    for a, b in CONNECTIONS:
        glow.line(frame, pts[a], pts[b], (255, 90, 20), 2)
    for a, b in SAME_HAND_RAYS:
        t = min(1.0, math.dist(pts[a], pts[b]) / 300)
        rc = (int(255 * t), int(80 + 120 * (1 - t)), 255)
        glow.line(frame, pts[a], pts[b], rc, 1, glow_thick=5)
    for j, pt in enumerate(pts):
        if j in TIPS:
            glow.circle(frame, pt, 5, (50, 50, 255))
        else:
            glow.circle(frame, pt, 4, (30, 200, 255))


def render_inter_hand(frame, glow, lm0, lm1):
    for ai, bi in INTER_HAND_PAIRS:
        pa, pb = lm0[ai], lm1[bi]
        t = min(1.0, math.dist(pa, pb) / 600)       # yakin = beyaz, uzak = magenta
        rc = (int(200 + 55 * t), int(50 * (1 - t)), int(200 + 55 * (1 - t)))
        tk = max(1, int(3 * (1 - t) + 1))
        glow.line(frame, pa, pb, rc, tk)
    # Bilekler arasi ana isin
    glow.line(frame, lm0[0], lm1[0], (180, 0, 255), 3, glow_thick=16)


def main():
    detector = create_landmarker(num_hands=2, det_conf=0.55, track_conf=0.5)
    cap = open_camera()
    ts, fps_counter, glow = Timestamp(), FPSCounter(), GlowLayer()
    print("Basladi — Q veya ESC ile cik.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[HATA] Kamera goruntusu alinamiyor!")
                break
            frame = cv2.flip(frame, 1)
            hands = detect_hands(detector, frame, ts)
            glow.begin(frame.shape)

            # Sabit sira: Left, Right — isin renkleri karelerde ziplamaz
            ordered = [hands[k][0] for k in sorted(hands)]
            for pts in ordered:
                render_hand(frame, glow, pts)
            if len(ordered) == 2:
                render_inter_hand(frame, glow, ordered[0], ordered[1])
            if ordered:
                glow.apply(frame)

            gestures = [detect_gesture(pts) for pts in ordered]
            draw_panel(frame, fps_counter.tick(), len(ordered), gestures)
            cv2.imshow("Hand Tracker", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty("Hand Tracker", cv2.WND_PROP_VISIBLE) < 1:
                break   # pencere X ile kapatildi
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        print("Kapatildi.")


if __name__ == "__main__":
    main()
