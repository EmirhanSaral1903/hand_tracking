"""
Enerji topu modu.

  Iki avucu birbirine yaklastir  -> aralarinda titreyen, sarj olan bir kure
                                    olusur, parmak uclarina simsekler cakar
  Elleri hizla ayir / it         -> kure hareket yonune firlar, ekran
                                    kenarinda sok dalgasiyla patlar
  Tek el                         -> avuc ustunde kucuk bir enerji kuresi
"""

from __future__ import annotations

import math
import random
from collections import deque

import cv2
import numpy as np

from hand_common import TIPS, dist

CHARGE_RATE   = 0.55    # saniyede sarj artisi
DECAY_RATE    = 0.8     # eller ayrilinca / kaybolunca sarj kaybi
CLOSE_FACTOR  = 3.2     # avuclar arasi mesafe < el boyu * bu -> sarj
MIN_LAUNCH    = 0.25    # firlatmak icin gereken en az sarj
MAX_SPARKS    = 800


def palm_of(pts):
    xs = [pts[i][0] for i in (0, 5, 9, 13, 17)]
    ys = [pts[i][1] for i in (0, 5, 9, 13, 17)]
    return sum(xs) / 5.0, sum(ys) / 5.0


def hand_size(pts):
    return max(20.0, dist(pts[0], pts[9]))


def lightning(p1, p2, jitter, segments=8):
    """p1 -> p2 arasi zikzak simsek noktalari."""
    (x1, y1), (x2, y2) = p1, p2
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / length, dx / length
    pts = [(int(x1), int(y1))]
    for i in range(1, segments):
        t = i / segments
        off = random.uniform(-jitter, jitter) * math.sin(math.pi * t)
        pts.append((int(x1 + dx * t + nx * off), int(y1 + dy * t + ny * off)))
    pts.append((int(x2), int(y2)))
    return np.array(pts, np.int32)


class EnergyBall:
    def __init__(self):
        self.reset()

    def reset(self):
        self.state = "idle"            # idle / orb / charging / flying
        self.charge = 0.0
        self.pos = None                # (x, y) float
        self.vel = (0.0, 0.0)
        self.radius = 0.0
        self.size = 60.0
        self.targets = []              # simsek hedefleri (parmak uclari)
        self.mid_hist = deque(maxlen=6)
        self.trail = deque(maxlen=14)
        self.sparks = np.zeros((0, 5), np.float32)   # x, y, vx, vy, life
        self.shocks = []               # (x, y, born)
        self.explosions = 0

    # ── Mantik ───────────────────────────────────────────────────────────
    def update(self, hands, now, dt, shape, boost=0.0):
        """hands: efekt jestindeki ellerin nokta listeleri."""
        h, w = shape[:2]
        dt = min(dt, 0.1)
        self._update_sparks(dt)

        if self.state == "flying":
            x, y = self.pos
            vx, vy = self.vel
            self.pos = (x + vx * dt, y + vy * dt)
            self.trail.append(self.pos)
            x, y = self.pos
            r = self.radius
            if x - r <= 0 or x + r >= w or y - r <= 0 or y + r >= h:   # kenara carpti
                self._explode((min(max(x, 0), w - 1), min(max(y, 0), h - 1)), now)
            return

        if len(hands) >= 2:
            a, b = hands[0], hands[1]
            pa, pb = palm_of(a), palm_of(b)
            self.size = (hand_size(a) + hand_size(b)) / 2
            mid = ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2)
            self.mid_hist.append((now, mid))
            self.targets = [a[t] for t in TIPS] + [b[t] for t in TIPS]
            if dist(pa, pb) < self.size * CLOSE_FACTOR:
                self.state = "charging"
                self.charge = min(1.0, self.charge + dt * CHARGE_RATE)
                self.pos = mid
                self.radius = self.size * (0.2 + 0.6 * self.charge) * (1 + 0.3 * boost)
                return
            if self.state == "charging":
                if self.charge >= MIN_LAUNCH:
                    self._launch()
                    return
                self.state = "idle"
        elif len(hands) == 1 and self.state != "charging":
            pts = hands[0]
            self.state = "orb"
            self.size = hand_size(pts)
            px, py = palm_of(pts)
            # Avucun biraz onunde (parmaklara dogru) yuzer
            self.pos = (px + (pts[9][0] - pts[0][0]) * 0.15, py + (pts[9][1] - pts[0][1]) * 0.15)
            self.radius = self.size * 0.22 * (1 + 0.5 * boost)
            self.targets = [pts[t] for t in TIPS]
            self.charge = max(0.0, self.charge - dt * DECAY_RATE)
            return

        # Eller yok ya da sarj birakildi: sonumle
        self.mid_hist.clear()
        self.targets = []
        self.charge = max(0.0, self.charge - dt * DECAY_RATE)
        if self.state == "orb" or self.charge <= 0:
            self.state = "idle"
            if self.charge <= 0:
                self.pos = None
        if self.state == "charging" and self.pos is not None:
            self.radius = self.size * (0.2 + 0.6 * self.charge)

    def _launch(self):
        vx = vy = 0.0
        if len(self.mid_hist) >= 2:
            (t0, m0), (t1, m1) = self.mid_hist[0], self.mid_hist[-1]
            if t1 > t0:
                vx, vy = (m1[0] - m0[0]) / (t1 - t0), (m1[1] - m0[1]) / (t1 - t0)
        speed = math.hypot(vx, vy)
        if speed < 150:                      # belirgin yon yoksa yukari firlat
            vx, vy, speed = 0.0, -1.0, 1.0
        target_speed = max(speed * 1.5, 700 + 900 * self.charge)
        self.vel = (vx / speed * target_speed, vy / speed * target_speed)
        self.state = "flying"
        self.targets = []
        self.trail.clear()

    def _explode(self, at, now):
        n = int(80 + 160 * max(self.charge, 0.3))
        ang = np.random.uniform(0, 2 * np.pi, n)
        spd = np.random.uniform(150, 650, n) * (0.6 + self.charge)
        new = np.stack([np.full(n, at[0]), np.full(n, at[1]),
                        np.cos(ang) * spd, np.sin(ang) * spd,
                        np.random.uniform(0.6, 1.0, n)], axis=1).astype(np.float32)
        self.sparks = np.concatenate([self.sparks, new])[-MAX_SPARKS:]
        self.shocks.append((at[0], at[1], now))
        self.explosions += 1
        self.state, self.charge, self.pos = "idle", 0.0, None
        self.trail.clear()

    def _update_sparks(self, dt):
        if not len(self.sparks):
            return
        s = self.sparks
        s[:, 0] += s[:, 2] * dt
        s[:, 1] += s[:, 3] * dt
        s[:, 2] *= 0.96
        s[:, 3] = s[:, 3] * 0.96 + 400 * dt
        s[:, 4] -= dt * 1.2
        self.sparks = s[s[:, 4] > 0]

    # ── Cizim ────────────────────────────────────────────────────────────
    def draw(self, canvas, glow, color, color2, now):
        for x, y, *_rest, life in self.sparks:
            cv2.circle(canvas, (int(x), int(y)), max(1, int(4 * life)), color2, -1, cv2.LINE_AA)
        alive = []
        for x, y, born in self.shocks:
            age = now - born
            if age < 0.6:
                a = 1 - age / 0.6
                glow.dirty = True
                cv2.circle(glow.ov, (int(x), int(y)), int(40 + age * 900), color, max(2, int(16 * a)),
                           cv2.LINE_AA)
                cv2.circle(canvas, (int(x), int(y)), int(40 + age * 900), (255, 255, 255),
                           max(1, int(4 * a)), cv2.LINE_AA)
                alive.append((x, y, born))
        self.shocks = alive

        if self.pos is None or self.state == "idle":
            return
        cx, cy = int(self.pos[0]), int(self.pos[1])
        r = max(4, int(self.radius * (1 + 0.07 * math.sin(now * 32) + random.uniform(-0.03, 0.03))))

        # Ucus izi
        pts = list(self.trail)
        for i in range(1, len(pts)):
            k = i / len(pts)
            glow.line(canvas, (int(pts[i - 1][0]), int(pts[i - 1][1])),
                      (int(pts[i][0]), int(pts[i][1])), color, max(1, int(r * 0.4 * k)),
                      max(2, int(r * 1.2 * k)))

        # Simsekler
        if self.targets:
            chance = 0.25 if self.state == "orb" else 0.35 + 0.5 * self.charge
            for t in self.targets:
                if random.random() < chance:
                    bolt = lightning((cx, cy), t, jitter=8 + 25 * max(self.charge, 0.3))
                    cv2.polylines(glow.ov, [bolt], False, color, 6, cv2.LINE_AA)
                    cv2.polylines(canvas, [bolt], False, (255, 255, 255), 1, cv2.LINE_AA)
                    glow.dirty = True

        # Kure: dis parlama + renkli govde + beyaz cekirdek + donen halkalar
        glow.circle(canvas, (cx, cy), r, color2, glow_r=int(r * 1.8))
        cv2.circle(canvas, (cx, cy), int(r * 0.6), (255, 255, 255), -1, cv2.LINE_AA)
        for k in range(2):
            ang = (now * 240 * (1 if k else -1)) % 360
            cv2.ellipse(canvas, (cx, cy), (int(r * 1.15), int(r * 0.45)), ang, 0, 360,
                        color, 1, cv2.LINE_AA)

    def status(self) -> str:
        if self.state == "charging":
            return f"Sarj %{int(self.charge * 100)}"
        return {"flying": "Firlatildi!", "orb": "Iki avucu birlestir"}.get(
            self.state, "Iki avucu birbirine yaklastir")
