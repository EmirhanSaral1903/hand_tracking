"""Jest tespiti, cizim katmani, ayarlar, ses seviyesi, menu ve goruntu hatti."""

import json

import numpy as np
import pytest

import main as app
import settings
from audio_level import AudioLevel
from conftest import FakeCap, make_hand
from hand_common import Timestamp, finger_states
from touch_menu import DWELL_TIME, TouchMenu


# ── Jestler ──────────────────────────────────────────────────────────────
@pytest.mark.parametrize("gesture, action, name", [
    ("open", "normal", "Open Hand"),
    ("point", "draw", "Pointing"),
    ("peace", "hover", "Peace"),
    ("fist", "erase", "Fist"),
])
def test_gestures(gesture, action, name):
    fs = finger_states(make_hand(500, 300, gesture))
    assert app.classify_action(fs) == action
    assert app.gesture_name(fs) == name


def test_timestamp_strictly_increasing():
    ts = Timestamp()
    values = [ts.next() for _ in range(200)]
    assert all(b > a for a, b in zip(values, values[1:]))


# ── Cizim katmani ────────────────────────────────────────────────────────
def test_draw_layer_purge_undo_erase():
    layer = app.DrawLayer(lifetime=10)
    layer.add((0, 0), (10, 0), (255, 0, 0), 3, now=0, stroke=1)
    layer.add((10, 0), (20, 0), (255, 0, 0), 3, now=1, stroke=1)
    layer.add((100, 100), (110, 100), (255, 0, 0), 3, now=2, stroke=2)
    assert layer.undo() and len(layer) == 2                 # son cizgi (2) tamamen gitti
    layer.erase_near((5, 0), 6)
    assert len(layer) == 1
    layer.purge(now=20)
    assert len(layer) == 0
    assert not layer.undo()


def test_draw_layer_permanent():
    layer = app.DrawLayer(lifetime=5, permanent=True)
    layer.add((0, 0), (10, 0), (255, 0, 0), 3, now=0, stroke=1)
    layer.purge(now=100)
    assert len(layer) == 1                                  # kalici: silinmez
    layer.set_permanent(False, now=100)
    layer.purge(now=101)
    assert len(layer) == 1                                  # sure bastan basladi
    layer.purge(now=106)
    assert len(layer) == 0


# ── Ayarlar ──────────────────────────────────────────────────────────────
def test_settings_roundtrip_and_validation(tmp_path):
    path = tmp_path / "config.json"
    assert settings.load(str(path)) == settings.DEFAULTS     # dosya yok
    cfg = dict(settings.DEFAULTS, mode=6, palette="Matrix", high_score=42)
    assert settings.save(cfg, str(path))
    assert settings.load(str(path))["high_score"] == 42
    path.write_text(json.dumps({"mode": "bozuk", "palette": "Ates", "bilinmeyen": 1}))
    loaded = settings.load(str(path))
    assert loaded["mode"] == settings.DEFAULTS["mode"] and loaded["palette"] == "Ates"
    path.write_text("{bozuk json")
    assert settings.load(str(path)) == settings.DEFAULTS


def test_cli_uses_saved_settings(tmp_path):
    path = tmp_path / "config.json"
    settings.save(dict(settings.DEFAULTS, mode=5, palette="Plazma", camera="2"), str(path))
    args = app.parse_args(["--config", str(path)])
    assert (args.mode, args.palette, args.camera) == (5, "Plazma", "2")
    args = app.parse_args(["--config", str(path), "--mode", "1"])
    assert args.mode == 1                                   # komut satiri onceliklidir
    args = app.parse_args(["--config", str(path), "--reset-config"])
    assert args.mode == settings.DEFAULTS["mode"]


def test_cli_never_starts_in_mouse_mode(tmp_path):
    path = tmp_path / "config.json"
    settings.save(dict(settings.DEFAULTS, mode=8), str(path))
    assert app.parse_args(["--config", str(path)]).mode != 8


@pytest.mark.parametrize("bad", [["--det-conf", "3"], ["--mode", "9"], ["--width", "10"],
                                 ["--draw-life", "0"], ["--palette", "Yok"]])
def test_cli_rejects_invalid(bad, tmp_path):
    with pytest.raises(SystemExit):
        app.parse_args(["--config", str(tmp_path / "c.json"), *bad])


# ── Ses seviyesi ─────────────────────────────────────────────────────────
def test_audio_level_gate_and_rise():
    a = AudioLevel()
    a.feed(0.001)
    for _ in range(10):
        a.update()
    assert a.level < 0.01                                   # gurultu kapisi
    a.feed(0.2)
    for _ in range(10):
        a.update()
    assert a.level > 0.8
    peak = a.level
    a.feed(0.0)
    a.update()
    assert 0.5 * peak < a.level < peak                      # yavas dusus
    for _ in range(100):
        a.update()
    assert a.level < 0.01


# ── Dokunmatik menu ──────────────────────────────────────────────────────
def test_touch_menu_dwell_fires_once():
    menu = TouchMenu([("A", "a"), ("B", "b")])
    menu.layout((720, 1280, 3))
    x1, y1, x2, y2 = menu.rects[1]
    tip = ((x1 + x2) // 2, (y1 + y2) // 2)
    assert menu.covers(tip) and not menu.covers((100, 100))
    assert menu.update([tip], 0.0) is None
    assert menu.update([tip], DWELL_TIME / 2) is None
    assert menu.update([tip], DWELL_TIME + 0.01) == "b"
    assert menu.update([tip], DWELL_TIME + 1.0) is None      # parmak cikana kadar tekrar yok
    menu.update([], 3.0)
    menu.update([tip], 3.1)
    assert menu.update([tip], 3.2 + DWELL_TIME) == "b"


# ── Goruntu hatti ────────────────────────────────────────────────────────
@pytest.mark.parametrize("threaded", [True, False])
def test_pipeline_delivers_all_frames_in_order(monkeypatch, threaded):
    seen = []

    def fake_detect(det, frame, ts):
        ts.next()
        seen.append(1)
        return {"n": len(seen)}

    monkeypatch.setattr(app, "detect_hands", fake_detect)
    pipe = app.FramePipeline(FakeCap(25, 64, 48), None, mirror=True, threaded=threaded)
    got = []
    while (item := pipe.get()) is not None:
        frame, hands = item
        assert frame.shape == (48, 64, 3)
        got.append(hands["n"])
    pipe.stop()
    assert got == list(range(1, 26))


def test_pipeline_forwards_worker_errors(monkeypatch):
    def boom(*a):
        raise RuntimeError("takip hatasi")

    monkeypatch.setattr(app, "detect_hands", boom)
    pipe = app.FramePipeline(FakeCap(5, 64, 48), None)
    with pytest.raises(RuntimeError, match="takip hatasi"):
        pipe.get()
    pipe.stop()


def test_glow_noop_when_clean():
    g = app.Glow()
    canvas = np.full((40, 60, 3), 7, np.uint8)
    g.begin(canvas.shape)
    g.apply(canvas)
    assert (canvas == 7).all()
