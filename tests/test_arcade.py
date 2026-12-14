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


@pytest.fixture(autouse=True)
def sprite_cache(tmp_path, monkeypatch):
    """Each test gets its own sprite cache folder (nothing written to the home folder)."""
    monkeypatch.setenv("REMOTION_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("REMOTION_SPRITE_CACHE", raising=False)
    return tmp_path / "cache" / "arcade"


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
    from game.arcade.mage import LightningMage
    assert isinstance(make_game(SQUAT), LaserDodge)
    assert isinstance(make_game(ARM), LightningMage)
    assert make_game(EXERCISES["sit_to_stand"]) is None             # no game yet: Climb is used


@pytest.fixture
def screen():
    pygame.init()
    pygame.display.set_mode((1, 1))
    yield pygame.Surface((640, 540))
    pygame.quit()


@pytest.mark.parametrize("info,good,short", [(SQUAT, 85, 140), (ARM, 95, 40)], ids=["laser", "mage"])
@pytest.mark.parametrize("label", ["correct", "incorrect", "form", "cheat"])
def test_every_game_draws_every_verdict(screen, label, info, good, short):
    g = make_game(info)
    st = state_for(info)
    g.draw(screen, (0, 0, 640, 540), st, short, now=0)
    g.on_rep(label, good if label == "correct" else short, st.plan.target, now=0.1)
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


def test_mage_arm_follows_the_shoulder_angle(screen):
    g = make_game(ARM)
    st = state_for(ARM)
    g.draw(screen, (0, 0, 640, 540), st, 15, now=0)
    low = g.joint(g.arm_angle(g.pose(15, st.plan.target)), "hand")
    high = g.joint(g.arm_angle(g.pose(st.plan.target, st.plan.target)), "hand")
    assert high[1] < low[1] - 15 and high[0] > low[0]            # raised arm (level 1: 15 -> 45 deg): higher, further out


def test_sprites_are_cached_between_runs(sprite_cache):
    from game.arcade import art
    calls = []

    def make():
        calls.append(1)
        from PIL import Image
        return Image.new("RGBA", (4, 4), (255, 0, 0, 255))

    a = art.cached("probe", __file__, make)
    b = art.cached("probe", __file__, make)
    assert calls == [1] and a.size == b.size == (4, 4)
    assert len(list(sprite_cache.glob("probe_*.png"))) == 1


def test_cache_can_be_switched_off(sprite_cache, monkeypatch):
    from game.arcade import art
    monkeypatch.setenv("REMOTION_SPRITE_CACHE", "0")
    from PIL import Image
    art.cached("off", __file__, lambda: Image.new("RGBA", (2, 2)))
    assert not sprite_cache.exists() or not list(sprite_cache.glob("off_*.png"))


# ---------------------------------------------------------------- review fixes (PR #22)

def test_clock_jumping_back_never_crashes_or_brightens_the_flash(screen):
    g = make_game(SQUAT)
    st = state_for(SQUAT)
    g.draw(screen, (0, 0, 640, 540), st, 170, now=100.0)
    g.on_rep("cheat", 150, st.plan.target, now=100.1)
    g.draw(screen, (0, 0, 640, 540), st, 170, now=100.1 + IMPACT_S)   # impact: flash = 1
    before = g.flash
    for now in (50.0, 10.0, 200.0, 0.0):                               # the Pi clock syncs and jumps around
        g.draw(screen, (0, 0, 640, 540), st, 170, now=now)
        assert 0.0 <= g.flash <= before


def test_no_target_and_unknown_angle_draw_without_crashing(screen):
    from types import SimpleNamespace
    g = make_game(ARM)
    st = state_for(ARM)
    st.plan = SimpleNamespace(level=1, target=None)
    g.draw(screen, (0, 0, 640, 540), st, None, now=0.0)
    g.draw(screen, (0, 0, 640, 540), st, float("nan"), now=0.2)
    assert g.pose(float("nan"), 45.0) == 0.0 and g.pose(30.0, None) == 0.0


def test_faded_glow_never_changes_the_shared_sprite(screen):
    g = make_game(SQUAT)
    full = g.glow_dot((255, 45, 111), 5)
    faded = g.glow_dot((255, 45, 111), 5, alpha=60)
    assert faded is not full and full.get_alpha() in (None, 255) and faded.get_alpha() == 32
    assert g.glow_dot((255, 45, 111), 5, alpha=63) is faded          # same fade level -> same cached copy


def test_panels_and_shadows_are_reused_between_frames(screen):
    g = make_game(SQUAT)
    st = state_for(SQUAT)
    def sprites():
        return {k: v for k, v in g._dots.items() if k[0] in ("panel", "shadow")}
    g.draw(screen, (0, 0, 640, 540), st, 170, now=0.0)
    first = sprites()
    for t in (0.2, 0.4, 0.6):
        g.draw(screen, (0, 0, 640, 540), st, 170, now=t)
    assert sprites().keys() == first.keys() and all(sprites()[k] is first[k] for k in first)
    assert g.shadow(140, 24) is g.shadow(140, 24)


def test_drone_knockback_fades_by_time_not_by_frame_rate(screen):
    st = state_for(ARM)
    left = {}
    for fps in (5, 30):
        g = make_game(ARM)
        g.draw(screen, (0, 0, 640, 540), st, 15, now=0.0)
        g.drone_dx = 30.0
        for i in range(1, fps + 1):                                    # one second of frames
            g.draw(screen, (0, 0, 640, 540), st, 15, now=i / fps)
        left[fps] = g.drone_dx
    assert left[5] == pytest.approx(left[30], rel=0.05)


def test_broken_or_half_written_cache_file_is_drawn_again(sprite_cache):
    from PIL import Image
    from game.arcade import art
    art.cached("probe2", __file__, lambda: Image.new("RGBA", (3, 3), (0, 255, 0, 255)))
    png = next(sprite_cache.glob("probe2_*.png"))
    png.write_bytes(b"\x89PNG\r\n\x1a\n broken")                         # crash while saving, disk error ...
    img = art.cached("probe2", __file__, lambda: Image.new("RGBA", (3, 3), (0, 0, 255, 255)))
    assert img.getpixel((0, 0)) == (0, 0, 255, 255)
    assert not list(sprite_cache.glob("*.tmp.png"))                     # no temp files left behind
    with Image.open(png) as again:
        assert again.size == (3, 3)                                      # the good file replaced the broken one
