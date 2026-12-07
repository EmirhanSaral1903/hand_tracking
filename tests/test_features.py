"""Enerji topu, balon oyunu ve fare kontrolu."""

import random

import pytest

from balloon_game import COUNTDOWN, GAME_TIME, Balloon, BalloonGame
from conftest import FakeMouse, make_hand
from energy_ball import EnergyBall
from mouse_control import EXIT_HOLD, MouseController

SHAPE = (720, 1280, 3)


# ── Enerji topu ──────────────────────────────────────────────────────────
def test_energy_ball_charge_launch_explode():
    ball = EnergyBall()
    t, dt = 0.0, 1 / 30
    for _ in range(60):                     # avuclar yakin: 2 sn sarj
        t += dt
        ball.update([make_hand(560, 360), make_hand(700, 360)], t, dt, SHAPE)
    assert ball.state == "charging" and ball.charge > 0.8

    for i in range(4):                      # eller hizla saga/sola ayrilip yukari kalkiyor
        t += dt
        ball.update([make_hand(560 - 120 * i, 360 - 60 * i), make_hand(700 + 120 * i, 360 - 60 * i)],
                    t, dt, SHAPE)
    assert ball.state == "flying"
    assert ball.vel[1] < 0                  # yukari dogru

    for _ in range(120):                    # kenara carpip patlamali
        t += dt
        ball.update([], t, dt, SHAPE)
        if ball.state == "idle":
            break
    assert ball.state == "idle" and ball.explosions == 1 and len(ball.sparks) > 0


def test_energy_ball_weak_charge_fizzles():
    ball = EnergyBall()
    ball.update([make_hand(560, 360), make_hand(700, 360)], 0.1, 0.1, SHAPE)   # cok kisa sarj
    ball.update([make_hand(100, 360), make_hand(1100, 360)], 0.2, 0.1, SHAPE)
    assert ball.state != "flying"


def test_energy_ball_single_hand_orb():
    ball = EnergyBall()
    ball.update([make_hand(500, 360)], 0.1, 1 / 30, SHAPE)
    assert ball.state == "orb" and ball.pos is not None
    ball.update([], 0.2, 1 / 30, SHAPE)
    assert ball.state == "idle"


# ── Balon oyunu ──────────────────────────────────────────────────────────
def _playing_game():
    g = BalloonGame(high_score=3)
    g.start(0.0)
    g.update([], COUNTDOWN + 0.01, 0.01, SHAPE)
    assert g.state == "play"
    g.next_spawn = 1e9                      # rastgele balon uretimini durdur
    return g


@pytest.mark.parametrize("kind, points", [("normal", 1), ("gold", 5)])
def test_balloon_pop_scores(kind, points):
    g = _playing_game()
    g.balloons = [Balloon(400, 300, 40, 0, kind, (0, 0, 255))]
    c = g.balloons[0].center(COUNTDOWN + 0.1)
    g.update([c], COUNTDOWN + 0.1, 0.0, SHAPE)
    assert g.score == points and not g.balloons


def test_balloon_bomb_and_combo():
    g = _playing_game()
    t = COUNTDOWN + 0.1
    for i in range(3):                      # hizli art arda 3 balon: 3. iki kat
        g.balloons = [Balloon(400, 300, 40, 0, "normal", (0, 0, 255))]
        g.update([g.balloons[0].center(t)], t, 0.0, SHAPE)
        t += 0.2
    assert g.score == 1 + 1 + 2
    g.balloons = [Balloon(400, 300, 40, 0, "bomb", (60, 60, 60))]
    g.update([g.balloons[0].center(t)], t, 0.0, SHAPE)
    assert g.score == 1 and g.combo == 0


def test_balloon_game_over_record_and_restart():
    g = _playing_game()
    g.score = 10
    g.update([], COUNTDOWN + GAME_TIME + 0.1, 0.01, SHAPE)
    assert g.state == "over" and g.new_record and g.high_score == 10
    end = COUNTDOWN + GAME_TIME + 0.2
    g.update([], end, 0.01, SHAPE, open_palm=True)
    g.update([], end + 1.1, 0.01, SHAPE, open_palm=True)
    assert g.state == "countdown" and g.score == 0 and g.high_score == 10


def test_balloons_spawn_and_stay_in_play_area():
    random.seed(1)
    g = BalloonGame()
    g.start(0.0)
    t = COUNTDOWN
    for _ in range(300):
        t += 1 / 30
        g.update([], t, 1 / 30, SHAPE, play_w=1000)
    assert g.balloons and all(b.x + b.r <= 1000 for b in g.balloons)


# ── Fare kontrolu ────────────────────────────────────────────────────────
def test_mouse_move_click_scroll_exit():
    fake = FakeMouse()
    m = MouseController(fake)
    assert m.ensure()
    m.update(make_hand(640, 300, "point"), SHAPE, now=0.0)
    assert fake.events[-1][0] == "move"

    pinch = make_hand(640, 300, "point")
    pinch[4] = pinch[8]                     # bas parmak isaret ucuna degdi
    m.update(pinch, SHAPE, now=0.1)
    assert ("down",) in fake.events and m.pressed
    m.update(make_hand(640, 300, "open"), SHAPE, now=0.3)
    assert fake.events[-1] == ("up",) or ("up",) in fake.events
    assert not m.pressed

    m.update(make_hand(640, 300, "peace"), SHAPE, now=0.4)
    m.update(make_hand(640, 250, "peace"), SHAPE, now=0.5)
    assert any(e[0] == "scroll" and e[1] > 0 for e in fake.events)

    assert m.update(make_hand(640, 300, "fist"), SHAPE, now=1.0) is None
    assert m.update(make_hand(640, 300, "fist"), SHAPE, now=1.0 + EXIT_HOLD + 0.01) == "exit"


def test_mouse_failsafe_releases_button():
    class Boom(FakeMouse):
        def move(self, x, y):
            raise RuntimeError("FailSafe")

    m = MouseController(Boom())
    m.pressed = True
    assert m.update(make_hand(640, 300, "point"), SHAPE, now=0.0) == "failsafe"
    assert not m.pressed and "durduruldu" in m.error


def test_mouse_maps_to_screen_corners():
    fake = FakeMouse()
    m = MouseController(fake)
    hand = make_hand(0, 0, "point")
    hand = [(x - hand[8][0] + 10, y - hand[8][1] + 10) for x, y in hand]   # isaret ucu sol ust kosede
    m.update(hand, SHAPE, now=0.0)
    assert fake.events[-1] == ("move", 0, 0)
