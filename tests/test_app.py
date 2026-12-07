"""Uygulamanin tamamini sahte kamerayla, ekransiz calistiran uctan uca testler."""

import glob
import os

import cv2

import main as app
import settings
from conftest import FakeMouse, make_hand, wave


def two_hands(f):
    """Sag el sirayla isaret / V / isaret / yumruk / acik; sol el hep acik."""
    g = ("point", "peace", "point", "fist", "open")[(f // 12) % 5]
    return {"Right": (make_hand(800, 350, g, shift=wave(f / 8)), "Right"),
            "Left": (make_hand(400, 350, "open", shift=wave(f / 8)), "Left")}


def test_all_modes_and_keys_run(app_factory, headless, tmp_path):
    keys = []
    for k in "12345678":
        keys += [ord(k)] + [255] * 12
    keys += [ord(c) for c in "6rtgpzaAhHmMs"] + [255] * 5 + [ord("v")] + [255] * 20 + [ord("v")]
    headless["keys"] = keys
    fx = app_factory(frames=170, script=two_hands, mouse=FakeMouse())
    fx.run()
    assert glob.glob(os.path.join(tmp_path, "cizim_*.png"))
    videos = glob.glob(os.path.join(tmp_path, "kayit_*.mp4"))
    assert videos and cv2.VideoCapture(videos[0]).get(cv2.CAP_PROP_FRAME_COUNT) > 0


def test_drawing_pen_lift_and_undo(app_factory, headless):
    # 0-19 isaret (cizgi 1), 20-29 V (kalem kalkik), 30-49 isaret (cizgi 2)
    def script(f):
        g = "peace" if 20 <= f < 30 else "point"
        return {"Right": (make_hand(300 + f * 12, 350, g), "Right")}

    fx = app_factory(["--mode", "3"], frames=50, script=script)
    fx.run()
    strokes = {s[5] for s in fx.draw_layer.segments}
    assert len(strokes) == 2                                 # kalem kalkinca yeni cizgi
    fx.do_action("undo")
    assert len({s[5] for s in fx.draw_layer.segments}) == 1


def test_menu_dwell_switches_mode(app_factory, headless):
    fx = app_factory(["--mode", "3"], frames=40)
    fx.menu.layout((720, 1280, 3))
    x1, y1, x2, y2 = fx.menu.rects[5]                       # "6 Enerji"
    target = ((x1 + x2) // 2, (y1 + y2) // 2)

    def script(f):
        hand = make_hand(0, 0, "open")
        dx, dy = target[0] - hand[8][0], target[1] - hand[8][1]
        return {"Right": ([(x + dx, y + dy) for x, y in hand], "Right")}

    fx2 = app_factory(["--mode", "3"], frames=40, script=script)
    real = app.time.perf_counter
    clock = {"t": 1000.0}

    def fake_clock():
        clock["t"] += 1 / 30
        return clock["t"]

    app.time.perf_counter = fake_clock
    try:
        fx2.run()
    finally:
        app.time.perf_counter = real
    assert fx2.mode == 6


def test_settings_saved_on_exit(app_factory, headless, tmp_path):
    headless["keys"] = [ord("5"), ord("r"), ord("t")]
    fx = app_factory(["--mode", "2", "--palette", "Neon"], frames=10)
    fx.game.high_score = 77
    fx.run()
    cfg = settings.load(str(tmp_path / "config.json"))
    assert cfg["mode"] == 5 and cfg["palette"] == "Ates" and cfg["trail"] is False
    assert cfg["high_score"] == 77


def test_mouse_mode_exit_with_fist(app_factory, headless):
    mouse = FakeMouse()

    def script(f):
        return {"Right": (make_hand(640, 360, "point" if f < 10 else "fist"), "Right")}

    fx = app_factory(["--mode", "8", "--no-menu"], frames=80, script=script, mouse=mouse)
    fx.mode = 8
    fx.prev_mode = 4
    real = app.time.perf_counter
    clock = {"t": 50.0}

    def fake_clock():
        clock["t"] += 1 / 30
        return clock["t"]

    app.time.perf_counter = fake_clock
    try:
        fx.run()
    finally:
        app.time.perf_counter = real
    assert any(e[0] == "move" for e in mouse.events)
    assert fx.mode == 4                                      # yumruk tutunca onceki moda dondu


def test_game_mode_runs_and_scores(app_factory, headless):
    def script(f):
        return {"Right": (make_hand(640, 360, "point"), "Right")}

    fx = app_factory(["--mode", "7"], frames=30, script=script)
    fx.game.start(app.time.perf_counter())
    fx.run()
    assert fx.game.state in ("countdown", "play")
