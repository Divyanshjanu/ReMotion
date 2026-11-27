"""Unit tests for the game rules (no screen needed)."""
from game.game import GameState
from game.levels import LevelPlan


def test_target_gets_deeper_each_level_until_goal():
    plan = LevelPlan(start_angle=100, goal_angle=90, step=5, reps_per_level=1)
    assert plan.target == 100
    assert plan.record_rep(98) is True and plan.target == 95
    assert plan.record_rep(94) is True and plan.target == 90
    assert plan.goal_reached
    assert plan.record_rep(85) is False and plan.target == 90   # never deeper than goal


def test_shallow_rep_does_not_count_for_level():
    plan = LevelPlan(start_angle=120, reps_per_level=1)
    assert plan.record_rep(130) is False
    assert plan.reps_on_target == 0


def test_good_rep_climbs_and_builds_streak():
    g = GameState()
    g.on_rep("correct", 100)
    g.on_rep("correct", 100)
    assert g.steps == 2 and g.streak == 2 and g.stars == 2


def test_bad_rep_resets_streak_but_keeps_steps():
    g = GameState()
    g.on_rep("correct", 100)
    g.on_rep("cheat", 100)
    assert g.steps == 1 and g.streak == 0 and g.best_streak == 1
    assert "back" in g.message


def test_level_up_message():
    g = GameState(plan=LevelPlan(start_angle=120, step=5, reps_per_level=2))
    g.on_rep("correct", 110)
    g.on_rep("correct", 110)
    assert g.plan.level == 2 and "LEVEL 2" in g.message


def test_idle_changes_nothing():
    g = GameState()
    g.on_rep("idle")
    assert g.steps == 0 and g.streak == 0


def test_draw_runs_without_a_window():
    import os
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    from game.game import draw_game
    pygame.init()
    surface = pygame.Surface((640, 480))
    fonts = {"small": pygame.font.SysFont(None, 26), "big": pygame.font.SysFont(None, 40)}
    g = GameState()
    for _ in range(12):
        g.on_rep("correct", 100)
    draw_game(surface, g, (0, 0, 640, 480), fonts)
    pygame.quit()
