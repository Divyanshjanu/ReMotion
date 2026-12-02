"""
ReMotion - "Climb" game.

Every good rep climbs one step up the mountain. Reaching the level's depth
target earns a star. Shallow reps and cheat reps do not climb, and the coach
tells the patient why. The physiotherapist's goal sets how deep the targets go.

GameState holds the rules (no graphics, easy to test).
draw_game() paints the game with pygame.
"""
from dataclasses import dataclass, field

from game.levels import LevelPlan

MESSAGES = {
    "correct": "Great rep! +1 step",
    "incorrect": "Go a little deeper",
    "cheat": "Keep your back straight",
    "form": "Check your form",
}


@dataclass
class GameState:
    plan: LevelPlan = field(default_factory=LevelPlan)
    steps: int = 0          # how high the climber is
    stars: int = 0          # reps that reached the depth target
    streak: int = 0         # good reps in a row
    best_streak: int = 0
    message: str = "Do a squat to start climbing!"
    flash: str = ""         # "good", "bad" or "level" for a short colour flash

    def on_rep(self, label, best=None, message=None):
        """Apply one judged rep to the game. 'message' overrides the default text."""
        if label == "idle":
            return
        if label != "correct":
            self.streak = 0
            self.message = message or MESSAGES.get(label, "")
            self.flash = "bad"
            return

        self.steps += 1
        self.streak += 1
        self.best_streak = max(self.best_streak, self.streak)
        self.message = MESSAGES["correct"]
        self.flash = "good"

        on_target = self.plan.reached(best)
        if on_target:
            self.stars += 1
        if self.plan.record_rep(best):
            self.message = f"LEVEL {self.plan.level}! New target {self.plan.target:.0f} deg"
            self.flash = "level"
        elif self.plan.goal_reached and on_target:
            self.message = "Goal reached! Amazing"


# ---------------------------------------------------------------------------
# Drawing (pygame). Kept separate so the rules above can be tested without a screen.
# ---------------------------------------------------------------------------
SKY, GROUND, STEP, CLIMBER = (24, 32, 56), (60, 45, 40), (120, 110, 100), (255, 200, 60)
WHITE, GREEN, RED, GOLD = (240, 240, 240), (80, 220, 120), (240, 80, 80), (255, 215, 0)
FLASH = {"good": GREEN, "bad": RED, "level": GOLD}
VISIBLE_STEPS = 10


def draw_game(surface, state, rect, fonts):
    """Paint the game inside 'rect' on a pygame surface."""
    import pygame

    x0, y0, w, h = (int(v) for v in rect)
    panel_h = 64                                   # message panel at the bottom
    play_h = h - panel_h
    pygame.draw.rect(surface, SKY, (x0, y0, w, h))

    # Staircase: the climber stays near the middle and the stairs scroll down
    step_w = w // (VISIBLE_STEPS + 2)
    step_h = play_h // (VISIBLE_STEPS + 4)
    first = max(0, state.steps - VISIBLE_STEPS // 2)
    base = y0 + play_h
    for i in range(VISIBLE_STEPS + 1):
        n = first + i
        sx = x0 + step_w * (i + 1)
        sy = base - step_h * (i + 2)
        pygame.draw.rect(surface, STEP, (sx, sy, step_w + 1, base - sy))
        if n % 5 == 0:
            surface.blit(fonts["small"].render(str(n), True, WHITE), (sx + 4, sy + 4))
    pygame.draw.rect(surface, GROUND, (x0, base - step_h, w, step_h))

    # Climber: a small figure standing on the current step
    i = state.steps - first
    cx = x0 + step_w * (i + 1) + step_w // 2
    feet = base - step_h * (i + 2)
    pygame.draw.line(surface, CLIMBER, (cx, feet - 12), (cx - 7, feet), 4)       # legs
    pygame.draw.line(surface, CLIMBER, (cx, feet - 12), (cx + 7, feet), 4)
    pygame.draw.line(surface, CLIMBER, (cx, feet - 12), (cx, feet - 32), 4)      # body
    pygame.draw.line(surface, CLIMBER, (cx - 10, feet - 26), (cx + 10, feet - 26), 4)  # arms
    pygame.draw.circle(surface, CLIMBER, (cx, feet - 40), 8)                    # head

    # Header: level, target, steps, stars, streak
    plan = state.plan
    lines = [f"Level {plan.level}   Target: {plan.target:.0f} deg   Goal: {plan.goal_angle:.0f} deg",
             f"Steps {state.steps}   Stars {state.stars}   Streak {state.streak}"]
    for k, text in enumerate(lines):
        surface.blit(fonts["small"].render(text, True, WHITE), (x0 + 16, y0 + 12 + 26 * k))

    # Coach message panel with a coloured top bar
    color = FLASH.get(state.flash, WHITE)
    pygame.draw.rect(surface, (14, 18, 32), (x0, base, w, panel_h))
    pygame.draw.rect(surface, color, (x0, base, w, 5))
    surface.blit(fonts["big"].render(state.message, True, color), (x0 + 16, base + 18))
