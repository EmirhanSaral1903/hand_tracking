"""
Balon patlatma mini oyunu.

  Asagidan yukselen balonlari isaret parmagi ucuyla patlat.
  Normal balon +1, altin balon +5, bomba -3.
  Art arda hizli patlatmalar (3+) puani ikiye katlar.
  Oyun bitince avucunu 1 sn acik tut (ya da SPACE) -> yeniden basla.
"""

from __future__ import annotations

import math
import random

import cv2
import numpy as np

from hand_common import dist, put_text

GAME_TIME   = 45.0
COUNTDOWN   = 3.0
COMBO_GAP   = 0.7      # bu surede art arda patlatma kombo sayilir
RESTART_HOLD = 1.0
POP_PAD     = 8

COLORS = [(60, 60, 255), (255, 120, 40), (60, 220, 60), (230, 80, 230), (40, 200, 255), (255, 220, 60)]


class Balloon:
    __slots__ = ("x", "y", "r", "vy", "phase", "color", "kind")

    def __init__(self, x, y, r, vy, kind, color):
        self.x, self.y, self.r, self.vy = x, y, r, vy
        self.phase = random.uniform(0, 2 * math.pi)
        self.kind, self.color = kind, color

    def center(self, now):
        return self.x + 12 * math.sin(now * 2 + self.phase), self.y


class BalloonGame:
    def __init__(self, high_score: int = 0):
        self.high_score = high_score
        self.state = "idle"
        self.score = 0
        self.new_record = False
        self.balloons = []
        self.popups = []       # (x, y, metin, renk, dogum)
        self.bursts = []       # (x, y, renk, dogum)
        self.flash = 0.0
        self.t0 = 0.0
        self.next_spawn = 0.0
        self.combo = 0
        self.last_pop = -10.0
        self.hold_since = None
        self.popped = 0

    def start(self, now):
        self.__init__(self.high_score)
        self.state = "countdown"
        self.t0 = now

    def time_left(self, now):
        return max(0.0, GAME_TIME - (now - self.t0 - COUNTDOWN))

    # ── Mantik ───────────────────────────────────────────────────────────
    def update(self, tips, now, dt, shape, play_w=None, open_palm=False):
        """
        tips: isaret parmagi uclari, play_w: balonlarin cikabilecegi genislik
        (sag taraftaki menuyu kapatmamak icin), open_palm: yeniden baslatma isareti.
        """
        h, w = shape[:2]
        play_w = play_w or w
        dt = min(dt, 0.1)

        if self.state == "idle":
            self.start(now)
        if self.state == "countdown":
            if now - self.t0 >= COUNTDOWN:
                self.state, self.next_spawn = "play", now
            return
        if self.state == "over":
            if open_palm:
                self.hold_since = self.hold_since or now
                if now - self.hold_since >= RESTART_HOLD:
                    self.start(now)
            else:
                self.hold_since = None
            return

        elapsed = now - self.t0 - COUNTDOWN
        if elapsed >= GAME_TIME:
            self._game_over()
            return

        scale = h / 720.0
        if now >= self.next_spawn:
            roll = random.random()
            kind = "bomb" if roll < 0.08 else "gold" if roll < 0.15 else "normal"
            r = (22 if kind == "gold" else random.randint(30, 44)) * scale
            x = random.uniform(r + 20, max(r + 21, play_w - r - 20))
            vy = (120 + elapsed * 4 + random.uniform(0, 60)) * scale * (1.4 if kind == "gold" else 1)
            color = (0, 215, 255) if kind == "gold" else (60, 60, 60) if kind == "bomb" \
                else random.choice(COLORS)
            self.balloons.append(Balloon(x, h + r, r, vy, kind, color))
            self.next_spawn = now + max(0.3, 0.9 - elapsed * 0.012)

        kept = []
        for b in self.balloons:
            b.y -= b.vy * dt
            c = b.center(now)
            if any(dist(c, t) <= b.r + POP_PAD for t in tips):
                self._pop(b, c, now)
            elif b.y + b.r * 2.5 > 0:
                kept.append(b)
        self.balloons = kept

    def _pop(self, b, c, now):
        self.popped += 1
        self.bursts.append((c[0], c[1], b.color, now))
        if b.kind == "bomb":
            self.score = max(0, self.score - 3)
            self.combo = 0
            self.flash = now
            self.popups.append((c[0], c[1], "-3", (0, 0, 255), now))
            return
        self.combo = self.combo + 1 if now - self.last_pop <= COMBO_GAP else 1
        self.last_pop = now
        pts = 5 if b.kind == "gold" else 1
        if self.combo >= 3:
            pts *= 2
        self.score += pts
        txt = f"+{pts}" + (f" x{self.combo}" if self.combo >= 3 else "")
        self.popups.append((c[0], c[1], txt, (0, 255, 255) if b.kind == "gold" else (255, 255, 255), now))

    def _game_over(self):
        self.state = "over"
        self.balloons.clear()
        self.new_record = self.score > self.high_score
        self.high_score = max(self.high_score, self.score)

    # ── Cizim ────────────────────────────────────────────────────────────
    def draw(self, canvas, now):
        h, w = canvas.shape[:2]
        for b in self.balloons:
            cx, cy = (int(v) for v in b.center(now))
            r = int(b.r)
            # ip
            string = np.array([(cx + int(4 * math.sin(now * 4 + k + b.phase)), cy + int(r * 1.15) + k * 6)
                               for k in range(8)], np.int32)
            cv2.polylines(canvas, [string], False, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.ellipse(canvas, (cx, cy), (r, int(r * 1.15)), 0, 0, 360, b.color, -1, cv2.LINE_AA)
            cv2.ellipse(canvas, (cx - r // 3, cy - r // 3), (max(2, r // 5), max(3, r // 3)), 30, 0, 360,
                        (255, 255, 255), -1, cv2.LINE_AA)
            if b.kind == "bomb":
                cv2.line(canvas, (cx - r // 2, cy - r // 2), (cx + r // 2, cy + r // 2), (0, 0, 255), 3, cv2.LINE_AA)
                cv2.line(canvas, (cx + r // 2, cy - r // 2), (cx - r // 2, cy + r // 2), (0, 0, 255), 3, cv2.LINE_AA)
            elif b.kind == "gold":
                cv2.ellipse(canvas, (cx, cy), (r + 4, int(r * 1.15) + 4), 0, 0, 360, (255, 255, 255), 1, cv2.LINE_AA)

        alive = []
        for x, y, color, born in self.bursts:
            age = now - born
            if age < 0.35:
                rr = int(20 + age * 220)
                for k in range(10):
                    a = k * math.pi / 5
                    p1 = (int(x + math.cos(a) * rr * 0.5), int(y + math.sin(a) * rr * 0.5))
                    p2 = (int(x + math.cos(a) * rr), int(y + math.sin(a) * rr))
                    cv2.line(canvas, p1, p2, color, 2, cv2.LINE_AA)
                alive.append((x, y, color, born))
        self.bursts = alive

        alive = []
        for x, y, txt, color, born in self.popups:
            age = now - born
            if age < 0.8:
                put_text(canvas, txt, (int(x) - 15, int(y - age * 80)), 0.9, color, 2)
                alive.append((x, y, txt, color, born))
        self.popups = alive

        if now - self.flash < 0.2:   # bomba: kirmizi flas
            overlay = np.full_like(canvas, (0, 0, 200))
            cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0, canvas)

        # Skor tablosu
        if self.state in ("play", "countdown"):
            txt = f"Skor {self.score}   Sure {self.time_left(now):4.1f}   En iyi {self.high_score}"
            put_text(canvas, txt, (w // 2 - 210, 40), 0.9, (255, 255, 255), 2)
        if self.state == "countdown":
            n = int(COUNTDOWN - (now - self.t0)) + 1
            put_text(canvas, str(n), (w // 2 - 30, h // 2 + 40), 4.0, (0, 255, 255), 8)
            put_text(canvas, "Balonlari isaret parmaginla patlat!", (w // 2 - 270, h // 2 + 110),
                     0.9, (255, 255, 255), 2)
        elif self.state == "over":
            x1, y1, x2, y2 = w // 2 - 300, h // 2 - 110, w // 2 + 300, h // 2 + 110
            region = canvas[max(0, y1):y2, max(0, x1):x2]
            cv2.addWeighted(region, 0.3, np.full_like(region, (25, 15, 10)), 0.7, 0, region)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
            put_text(canvas, "OYUN BITTI", (w // 2 - 120, y1 + 50), 1.2, (0, 255, 255), 3)
            put_text(canvas, f"Skor: {self.score}    En iyi: {self.high_score}", (w // 2 - 170, y1 + 105),
                     0.9, (255, 255, 255), 2)
            if self.new_record:
                put_text(canvas, "YENI REKOR!", (w // 2 - 90, y1 + 145), 0.9, (0, 200, 255), 2)
            hold = 0.0 if self.hold_since is None else min(1.0, (now - self.hold_since) / RESTART_HOLD)
            put_text(canvas, "Tekrar: avucunu 1 sn acik tut / SPACE", (w // 2 - 230, y2 - 20),
                     0.7, (200, 220, 220), 1)
            if hold > 0:
                cv2.rectangle(canvas, (x1 + 10, y2 - 10), (x1 + 10 + int((x2 - x1 - 20) * hold), y2 - 6),
                              (0, 255, 180), -1)
