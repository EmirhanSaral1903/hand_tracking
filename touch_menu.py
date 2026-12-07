"""
Ekrandaki dokunmatik menu — parmagi bir butonun ustunde kisa sure tutunca
(dwell) buton tetiklenir. Klavyeye gerek kalmadan mod / palet degistirilir.
"""

from __future__ import annotations

import cv2
import numpy as np

from hand_common import put_text

DWELL_TIME = 0.6     # tetiklemek icin bekleme suresi (sn)
MENU_W     = 92
MARGIN     = 8
TOP        = 60


class TouchMenu:
    def __init__(self, items):
        """items: [(etiket, aksiyon), ...]"""
        self.items = list(items)
        self.rects = []
        self.x0 = 0
        self._shape = None
        self._hover = None       # ustunde durulan buton indeksi
        self._since = 0.0
        self._fired = False

    def layout(self, shape) -> None:
        if shape[:2] == self._shape:
            return
        h, w = shape[:2]
        self._shape = shape[:2]
        n = len(self.items)
        bh = max(24, min(52, (h - TOP - 40) // n))
        self.x0 = w - MENU_W - MARGIN
        self.rects = [(self.x0, TOP + i * bh, w - MARGIN, TOP + (i + 1) * bh - 4) for i in range(n)]

    def covers(self, pt) -> bool:
        """Nokta menu sutununun ustunde mi? (cizim burada yapilmaz)"""
        return bool(self.rects) and pt[0] >= self.x0 - 10 and \
            self.rects[0][1] - 10 <= pt[1] <= self.rects[-1][3] + 10

    def _hit(self, pt):
        for i, (x1, y1, x2, y2) in enumerate(self.rects):
            if x1 <= pt[0] <= x2 and y1 <= pt[1] <= y2:
                return i
        return None

    def update(self, tips, now):
        """Parmak uclarini ver; tetiklenen aksiyonu (ya da None) dondurur."""
        hit = next((i for i in (self._hit(p) for p in tips) if i is not None), None)
        if hit is None:
            self._hover, self._fired = None, False
            return None
        if hit != self._hover:
            self._hover, self._since, self._fired = hit, now, False
            return None
        if not self._fired and now - self._since >= DWELL_TIME:
            self._fired = True       # parmak cikana kadar tekrar tetiklenmez
            return self.items[hit][1]
        return None

    def draw(self, canvas, now, active=(), accent=(0, 255, 220)):
        if not self.rects:
            return
        x1, y1 = self.rects[0][:2]
        x2, y2 = self.rects[-1][2:]
        region = canvas[y1:y2, x1:x2]
        cv2.addWeighted(region, 0.45, np.full_like(region, (20, 12, 10)), 0.55, 0, region)
        for i, ((label, action), (bx1, by1, bx2, by2)) in enumerate(zip(self.items, self.rects)):
            on = action in active
            col = accent if on else (150, 160, 170)
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), col, 2 if on else 1, cv2.LINE_AA)
            put_text(canvas, label, (bx1 + 6, (by1 + by2) // 2 + 5), 0.42, col, 1)
            if i == self._hover and not self._fired:
                prog = min(1.0, (now - self._since) / DWELL_TIME)
                cv2.rectangle(canvas, (bx1, by2 - 4), (bx1 + int((bx2 - bx1) * prog), by2),
                              accent, -1)
