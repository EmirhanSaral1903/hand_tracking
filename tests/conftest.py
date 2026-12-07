"""
Ortak test araclari: kamera ve MediaPipe olmadan uygulamayi calistirmak icin
sentetik el noktalari, sahte kamera ve sahte el algilayici.
"""

import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def make_hand(cx, cy, gesture="open", scale=1.0, shift=0.0):
    """
    21 noktali sentetik el. gesture: open / point / peace / fist.
    Bilek altta, parmaklar yukari bakar.
    """
    pts = [(cx, cy + 120)]                                   # 0: bilek
    bases = {1: (-60, 60), 5: (-40, 0), 9: (-10, -10), 13: (20, 0), 17: (45, 15)}
    for f, (bx, by) in bases.items():
        if f == 1:                                           # bas parmak (1-4)
            ext = gesture == "open"
            for k in range(4):
                pts.append((cx + bx - (25 * k if ext else 8 * k), cy + by - (10 * k if ext else 15 * k)))
            if not ext:
                pts[-1] = (cx - 20, cy + 20)                 # uc avuca katlanmis
            continue
        ext = gesture == "open" or (gesture == "point" and f == 5) or \
            (gesture == "peace" and f in (5, 9))
        for k in range(4):
            pts.append((cx + bx, cy + by - 35 * k) if ext else (cx + bx, cy + by - (0, 25, 10, -5)[k]))
    return [(int((x - cx) * scale + cx + shift), int((y - cy) * scale + cy)) for x, y in pts]


class FakeCap:
    def __init__(self, n=60, w=1280, h=720):
        self.n, self.w, self.h, self.i = n, w, h, 0

    def read(self):
        self.i += 1
        if self.i > self.n:
            return False, None
        return True, np.full((self.h, self.w, 3), 40, np.uint8)

    def release(self):
        pass

    def set(self, *a):
        return True


class FakeDetector:
    def close(self):
        pass


class FakeMouse:
    def __init__(self):
        self.events = []

    def size(self):
        return (1920, 1080)

    def move(self, x, y):
        self.events.append(("move", x, y))

    def down(self):
        self.events.append(("down",))

    def up(self):
        self.events.append(("up",))

    def scroll(self, n):
        self.events.append(("scroll", n))


@pytest.fixture
def headless(monkeypatch):
    """OpenCV pencere fonksiyonlarini etkisizlestir; tus dizisi verilebilir."""
    import cv2
    state = {"keys": []}

    def wait_key(_):
        return state["keys"].pop(0) if state["keys"] else 255

    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "waitKey", wait_key)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    return state


@pytest.fixture
def app_factory(monkeypatch, tmp_path, headless):
    """Sahte kamera + sahte algilayici ile HandFX olusturur."""
    import main as app

    def factory(argv=(), frames=60, script=None, mouse=None):
        """script(frame_no) -> {"Right": (pts, "Right"), ...}"""
        counter = {"f": 0}

        def fake_detect(det, frame, ts):
            ts.next()
            counter["f"] += 1
            if script is None:
                return {}
            s = frame.shape[1] / 1280
            out = {}
            for k, (pts, label) in script(counter["f"]).items():
                out[k] = ([(int(x * s), int(y * s)) for x, y in pts], label)
            return out

        monkeypatch.setattr(app, "open_camera", lambda *a, **k: FakeCap(frames))
        monkeypatch.setattr(app, "create_landmarker", lambda *a, **k: FakeDetector())
        monkeypatch.setattr(app, "detect_hands", fake_detect)
        args = app.parse_args(["--config", str(tmp_path / "config.json"),
                               "--save-dir", str(tmp_path), *argv])
        return app.HandFX(args, mouse_backend=mouse)

    return factory


def wave(t, amp=80):
    return amp * math.sin(t)
