"""Arcade games: angle -> pose, scoring, replay timing, rendering and the headless preview."""
import os

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
pygame = pytest.importorskip("pygame")
pytest.importorskip("PIL")

from game.arcade import make_game                       # noqa: E402
from game.arcade.base import IMPACT_S, REPLAY_S, ArcadeGame  # noqa: E402
from game.game import GameState                         # noqa: E402
from game.levels import LevelPlan                       # noqa: E402
from therapy.exercises import EXERCISES                 # noqa: E402

SQUAT, ARM = EXERCISES["squat"], EXERCISES["arm_raise"]


def state_for(info):
    return GameState(plan=LevelPlan(start_angle=info.default_start, goal_angle=info.default_goal,
                                    lower_is_better=info.lower_is_better))


def test_pose_follows_the_joint_angle_in_the_exercise_direction():
    knee, arm = ArcadeGame(SQUAT), ArcadeGame(ARM)
    assert knee.pose(175, 90) == 0 and knee.pose(90, 90) == 1 and knee.pose(60, 90) == 1
    assert knee.pose(132.5, 90) == pytest.approx(0.5)
    assert arm.pose(15, 90) == 0 and arm.pose(90, 90) == 1 and arm.pose(52.5, 90) == pytest.approx(0.5)
    assert knee.pose(None, 90) == 0


def test_scoring_combo_and_shield_refill():
    g = ArcadeGame(SQUAT)
    for i in range(6):
        g.on_rep("correct", 90, 90, now=i)
    assert g.combo == 6 and g.score == 100 + 200 + 300 + 400 + 500 + 500
    g.on_rep("form", 100, 90, now=10)
    assert g.combo == 0 and g.score == 2040 and g.shield == 3
    for i in range(3):
        g.on_rep("incorrect" if i % 2 else "cheat", 150, 90, now=11 + i)
    assert g.shield == 0
    g.update(13 + 2.4, 170, 90)
    assert g.shield == 0
    g.update(13 + 2.6, 170, 90)
    assert g.shield == 3


def test_replay_goes_to_the_rep_best_then_back_to_live():
    g = ArcadeGame(SQUAT)
    g.update(0, 175, 90)
    g.on_rep("correct", 85, 90, now=0)
    assert g.current_pose(0) == pytest.approx(0)
    assert g.current_pose(0.5) == pytest.approx(1)
    g.update(REPLAY_S + 0.1, 175, 90)
    assert g.outcome is None and g.current_pose(REPLAY_S + 0.1) == 0


def test_short_rep_never_replays_as_a_full_squat():
    g = ArcadeGame(SQUAT)
    g.on_rep("incorrect", 90, 90, now=0)          # angle says deep, verdict says not far enough
    assert g.outcome.p_best <= 0.6


def test_impact_fires_once_and_bad_reps_shake():
    hits = []

    class Probe(ArcadeGame):
        def impact(self, label):
            hits.append(label)

    g = Probe(SQUAT)
    g.on_rep("cheat", 150, 90, now=0)
    for t in np.arange(0, REPLAY_S, 0.05):
        g.update(float(t), 170, 90)
    assert hits == ["cheat"] and (g.shake > 0 or g.flash > 0)


def test_ignores_unknown_labels():
    g = ArcadeGame(SQUAT)
    g.on_rep("idle", None, 90, now=0)
    assert g.outcome is None and g.score == 0


def test_make_game_per_exercise():
    from game.arcade.laser import LaserDodge
    assert isinstance(make_game(SQUAT), LaserDodge)
    assert make_game(EXERCISES["sit_to_stand"]) is None             # no game yet: Climb is used


@pytest.fixture
def screen():
    pygame.init()
    pygame.display.set_mode((1, 1))
    yield pygame.Surface((640, 540))
    pygame.quit()


@pytest.mark.parametrize("label", ["correct", "incorrect", "form", "cheat"])
def test_laser_dodge_draws_every_verdict(screen, label):
    g = make_game(SQUAT)
    st = state_for(SQUAT)
    g.draw(screen, (0, 0, 640, 540), st, 150, now=0)
    g.on_rep(label, 85 if label == "correct" else 140, st.plan.target, now=0.1)
    for t in np.arange(0.1, 0.1 + REPLAY_S, 0.1):
        g.draw(screen, (0, 0, 640, 540), st, 170, now=float(t))
    assert g.outcome is None or g.outcome.impact_done
    assert screen.get_at((320, 200)) != (0, 0, 0, 255)          # something was painted


def test_deeper_squat_lowers_the_ninja_head(screen):
    g = make_game(SQUAT)
    g.load()
    assert g.head_pos(1.0)[1] > g.head_pos(0.0)[1] + 50
    assert g.head_pos(0.0)[1] < g.beam_y + 25 < g.head_pos(1.0)[1]   # standing gets hit, deep squat ducks


def test_headless_preview_shows_camera_and_game_side_by_side(screen):
    from experiments.play import CAM_W, WINDOW_H, WINDOW_W, with_game
    g = make_game(SQUAT, (WINDOW_W - CAM_W, WINDOW_H))
    frame = np.zeros((480, 640, 3), np.uint8)
    out = with_game(frame, g, state_for(SQUAT), 160, now=1.0)
    assert out.shape[0] == WINDOW_H and out.shape[1] == int(640 * WINDOW_H / 480) + WINDOW_W - CAM_W
    assert out[:, -10:].any()
