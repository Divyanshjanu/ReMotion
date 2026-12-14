"""
ReMotion arcade - shared game logic for every exercise game.

How a rep becomes game action:
  * between reps the character copies the patient's LIVE joint angle (a mirror);
  * when the coach judges a rep, a short "replay" (about 1.5 s) plays: the character
    goes to the rep's best angle and the obstacle hits or misses, depending on the verdict.
The camera and judging code is untouched: a game only gets (verdict, best angle, live angle).

Verdicts (same labels as the coach): correct, incorrect (not far enough), form, cheat.
Scoring: a good rep adds 100 x combo (max x5); form off adds 40; not far enough and cheat
cost one shield bar. The shield refills after a short pause: a physio game never ends in a
"game over" that stops the session.
"""
import math
import random

REPLAY_S = 1.6        # length of the replay after each judged rep
ALPHA_STEP = 32       # particle fade levels for the cached glow sprites
IMPACT_S = 0.45       # moment in the replay when the obstacle reaches the character
RISE_S, HOLD_S, FALL_S = 0.3, 0.9, 1.25

VERDICT_COLORS = {"correct": (74, 222, 128), "incorrect": (250, 204, 21), "form": (251, 146, 60),
                  "cheat": (248, 113, 113), "idle": (226, 232, 240)}
VERDICTS = ("correct", "incorrect", "form", "cheat")


def ease(t):
    t = max(0.0, min(1.0, t))
    return 2 * t * t if t < .5 else 1 - (-2 * t + 2) ** 2 / 2


class Outcome:
    def __init__(self, label, p_best, start):
        self.label, self.p_best, self.start = label, p_best, start
        self.impact_done = False

    def t(self, now):
        return now - self.start

    def pose(self, now, live_p):
        """Replay pose: up to the rep's best, hold, then back to the live pose."""
        t = self.t(now)
        if t < RISE_S:
            return live_p + (self.p_best - live_p) * ease(t / RISE_S)
        if t < HOLD_S:
            return self.p_best
        if t < FALL_S:
            return self.p_best + (live_p - self.p_best) * ease((t - HOLD_S) / (FALL_S - HOLD_S))
        return live_p


class Particles:
    def __init__(self):
        self.items, self.rings = [], []

    def burst(self, x, y, color, n, speed, gravity=180.0):
        for _ in range(n):
            a, s = random.uniform(0, math.tau), random.uniform(.2, 1) * speed
            self.items.append([x, y, math.cos(a) * s, math.sin(a) * s - 40, random.uniform(.5, 1.1),
                               color, random.uniform(2, 4.5), gravity])

    def ring(self, x, y, color, speed=420.0):
        self.rings.append([x, y, 8.0, color, 1.0, speed])

    def step(self, dt):
        for p in self.items:
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[3] += p[7] * dt
            p[4] -= dt
        self.items = [p for p in self.items if p[4] > 0]
        for r in self.rings:
            r[2] += r[5] * dt
            r[4] -= dt * 1.8
        self.rings = [r for r in self.rings if r[4] > 0]

    def draw(self, surf, glow_dot):
        import pygame
        for x, y, r, color, a, _ in self.rings:
            pygame.draw.circle(surf, tuple(int(c * a) for c in color), (int(x), int(y)), int(r), max(1, int(5 * a)))
        for x, y, _, _, life, color, size, _ in self.items:
            dot = glow_dot(color, int(size), int(255 * min(1, life * 2)))
            surf.blit(dot, (x - dot.get_width() / 2, y - dot.get_height() / 2),
                      special_flags=pygame.BLEND_ADD)


class ArcadeGame:
    """Base class: subclasses paint the background, the character and the obstacle."""
    title = "Arcade"
    accent = (34, 211, 238)
    banners = {}          # verdict -> big text shown at impact, e.g. {"correct": "DODGE!"}
    start_message = "Start when you are ready"
    rest_angle = None     # angle at rest; default: 175 for knee exercises, 15 for raises

    def __init__(self, info, size=(640, 540)):
        self.info = info
        self.w, self.h = size
        self.ground = self.h - 140
        self.score, self.combo, self.shield = 0, 0, 3
        self.refill_at = None
        self.outcome = None
        self.fx = Particles()
        self.shake, self.flash = 0.0, 0.0
        self.last = None
        self.live_p = 0.0
        self._dots, self._fonts, self._scene, self._overlay = {}, None, None, None
        self.loaded = False

    # ---------- rules (no pygame) ----------
    def rest(self):
        if self.rest_angle is not None:
            return self.rest_angle
        return 175.0 if self.info.lower_is_better else 15.0

    def pose(self, angle, target):
        """Joint angle -> pose 0 (rest) .. 1 (target reached). Past the target stays 1."""
        if angle is None or target is None or not (math.isfinite(angle) and math.isfinite(target)):
            return 0.0
        rest = self.rest()
        span = (rest - target) if self.info.lower_is_better else (target - rest)
        if abs(span) < 1e-6:
            return 0.0
        moved = (rest - angle) if self.info.lower_is_better else (angle - rest)
        return max(0.0, min(1.0, moved / span))

    def on_rep(self, label, best, target, now):
        """A judged rep: start the replay and update score, combo and shield."""
        if label not in VERDICTS:
            return
        p = self.pose(best, target)
        if label == "correct":
            p = max(p, 1.0)
        elif label == "incorrect":
            p = min(p, 0.6)
        self.outcome = Outcome(label, p, now)
        if label == "correct":
            self.combo += 1
            self.score += 100 * min(self.combo, 5)
        elif label == "form":
            self.combo = 0
            self.score += 40
        else:
            self.combo = 0
            self.shield = max(0, self.shield - 1)
            if self.shield == 0:
                self.refill_at = now + 2.5

    def update(self, now, angle, target):
        # never negative: the Pi has no clock battery and its clock can jump back when it syncs
        dt = 0.0 if self.last is None else max(0.0, min(0.5, now - self.last))
        self.last = now
        self.live_p = self.pose(angle, target)
        if self.refill_at is not None and now >= self.refill_at:
            self.shield, self.refill_at = 3, None
        o = self.outcome
        if o is not None and o.t(now) >= IMPACT_S and not o.impact_done:
            o.impact_done = True
            self.impact(o.label)
            if o.label in ("incorrect", "cheat"):
                self.shake, self.flash = 14.0, 1.0
        if o is not None and o.t(now) > REPLAY_S:
            self.outcome = None
        self.fx.step(dt)
        self.shake *= 0.85 ** (dt * 30)
        self.flash *= 0.88 ** (dt * 30)
        return dt

    def current_pose(self, now):
        return self.outcome.pose(now, self.live_p) if self.outcome else self.live_p

    def leaning(self, now):
        """Cheat replays show the body leaning (degrees)."""
        o = self.outcome
        if o is None or o.label != "cheat":
            return 0.0
        t = o.t(now)
        return 14.0 * ease(t / RISE_S) if t < HOLD_S else 14.0 * (1 - ease((t - HOLD_S) / .35))

    # ---------- hooks for subclasses ----------
    def load(self):
        """Pre-render sprites and the background (called once, needs pygame)."""

    def impact(self, label):
        """The obstacle reaches the character: start particles etc."""

    def draw_world(self, scene, now, p):
        """Paint background, character and obstacle on 'scene' (w x h)."""

    # ---------- drawing ----------
    def glow_dot(self, color, size, alpha=255):
        """Cached glow sprite. Faded copies are cached per alpha step, so a shared sprite is never changed."""
        alpha = max(0, min(255, int(alpha)))
        if alpha < 255:
            step = alpha // ALPHA_STEP * ALPHA_STEP          # 8 fade levels are enough for particles
            key = (color, size, step)
            if key not in self._dots:
                faded = self.glow_dot(color, size).copy()
                faded.set_alpha(step)
                self._dots[key] = faded
            return self._dots[key]
        key = (color, size)
        if key not in self._dots:
            import pygame
            r = size * 3
            surf = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
            for i in range(r, 0, -1):
                k = (1 - i / r) ** 2
                pygame.draw.circle(surf, tuple(int(c * k) for c in color) + (255,), (r, r), i)
            pygame.draw.circle(surf, (255, 255, 255, 255), (r, r), max(1, size // 2))
            self._dots[key] = surf
        return self._dots[key]

    def fonts(self):
        if self._fonts is None:
            import pygame
            pygame.font.init()
            self._fonts = {k: pygame.font.SysFont("dejavusans,arial,helvetica", s, bold=True)
                           for k, s in (("tiny", 13), ("small", 17), ("mid", 24), ("big", 34))}
        return self._fonts

    def draw(self, surface, rect, state, angle, now):
        """Called every frame by the game loop (same place as the old draw_game)."""
        import pygame
        if not self.loaded:
            self.load()
            self.loaded = True
        target = state.plan.target
        self.update(now, angle, target)
        x0, y0, w, h = (int(v) for v in rect)
        if self._scene is None or self._scene.get_size() != (self.w, self.h):
            self._scene = pygame.Surface((self.w, self.h))
        scene = self._scene
        self.draw_world(scene, now, self.current_pose(now))
        self.fx.draw(scene, self.glow_dot)
        if self.flash > 0.03:
            red = self.overlay()
            red.fill((255, 30, 60, int(90 * min(1.0, self.flash))))
            scene.blit(red, (0, 0))
        self.draw_hud(scene, state, angle, now)
        out = scene if (w, h) == (self.w, self.h) else pygame.transform.smoothscale(scene, (w, h))
        dx = dy = 0
        if self.shake > 0.5:
            dx, dy = random.uniform(-1, 1) * self.shake, random.uniform(-1, 1) * self.shake
        clip = surface.get_clip()
        surface.set_clip(pygame.Rect(x0, y0, w, h))
        if dx or dy:
            surface.fill((5, 3, 12), (x0, y0, w, h))
        surface.blit(out, (x0 + dx, y0 + dy))
        surface.set_clip(clip)

    def overlay(self):
        """One full-size see-through surface, reused (flash, lightning glow)."""
        import pygame
        if self._overlay is None or self._overlay.get_size() != (self.w, self.h):
            self._overlay = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        return self._overlay

    def cached_surface(self, key, make):
        """Small sprites drawn once and reused every frame (panels, shadows)."""
        if key not in self._dots:
            self._dots[key] = make()
        return self._dots[key]

    def panel(self, scene, x, y, w, h, alpha=170):
        import pygame
        w, h = int(w), int(h)

        def make():
            box = pygame.Surface((w, h), pygame.SRCALPHA)
            pygame.draw.rect(box, (5, 7, 15, alpha), (0, 0, w, h), border_radius=12)
            return box
        scene.blit(self.cached_surface(("panel", w, h, alpha), make), (x, y))

    def shadow(self, w, h):
        """Soft ellipse under a character."""
        import pygame

        def make():
            sh = pygame.Surface((w, h), pygame.SRCALPHA)
            pygame.draw.ellipse(sh, (0, 0, 0, 120), (0, 0, w, h))
            return sh
        return self.cached_surface(("shadow", w, h), make)

    def draw_hud(self, scene, state, angle, now):
        import pygame
        f = self.fonts()
        white, grey = (248, 250, 252), (148, 163, 184)
        self.panel(scene, 12, 12, 200, 56)
        scene.blit(f["tiny"].render("SCORE", True, grey), (24, 18))
        scene.blit(f["mid"].render(f"{self.score:05d}", True, white), (24, 34))
        if self.combo > 1:
            scene.blit(f["tiny"].render("COMBO", True, grey), (138, 18))
            scene.blit(f["mid"].render(f"x{min(self.combo, 5)}", True, (196, 181, 253)), (138, 34))
        self.panel(scene, self.w - 156, 12, 144, 56)
        scene.blit(f["tiny"].render("SHIELD", True, grey), (self.w - 144, 18))
        for i in range(3):
            col = self.accent if i < self.shield else (30, 41, 59)
            pygame.draw.rect(scene, col, (self.w - 144 + i * 42, 40, 34, 14), border_radius=5)
        plan = state.plan
        goal = f"{plan.target:.0f}°" if plan.target is not None else "–"
        lvl = f["small"].render(f"Level {plan.level}  ·  target {goal}", True, white)
        self.panel(scene, self.w / 2 - lvl.get_width() / 2 - 12, 12, lvl.get_width() + 24, 30)
        scene.blit(lvl, (self.w / 2 - lvl.get_width() / 2, 17))

        # live angle gauge: bar fills toward the target, turns green when reached
        gy = self.h - 112
        self.panel(scene, 12, gy - 4, self.w - 24, 40)
        name = (self.info.short_angle or self.info.angle).capitalize()
        txt = f["small"].render(f"{name} {angle:.0f}°" if angle is not None else f"{name} –", True, white)
        scene.blit(txt, (24, gy + 6))
        bx, bw = 150, self.w - 190
        pygame.draw.rect(scene, (30, 41, 59), (bx, gy + 12, bw, 10), border_radius=5)
        p = self.live_p
        ok = p >= 1.0
        pygame.draw.rect(scene, (74, 222, 128) if ok else self.accent, (bx, gy + 12, max(10, int(bw * p)), 10),
                         border_radius=5)
        pygame.draw.rect(scene, white, (bx + bw - 2, gy + 6, 4, 22))

        # outcome banner during the replay (DODGE!, HIT ...), set by each game
        o = self.outcome
        if o is not None and o.t(now) >= IMPACT_S and o.label in self.banners:
            k = min(1.0, (o.t(now) - IMPACT_S) / 0.12)
            text = f["big"].render(self.banners[o.label], True, VERDICT_COLORS[o.label])
            if k < 1:
                text = pygame.transform.smoothscale(text, (max(1, int(text.get_width() * (.6 + .4 * k))),
                                                           max(1, int(text.get_height() * (.6 + .4 * k)))))
            bx, by = self.w / 2 - text.get_width() / 2, 58
            self.panel(scene, bx - 16, by - 6, text.get_width() + 32, text.get_height() + 12, 200)
            pygame.draw.rect(scene, VERDICT_COLORS[o.label], (bx - 16, by - 6, text.get_width() + 32,
                                                              text.get_height() + 12), 2, border_radius=12)
            scene.blit(text, (bx, by))

        # coach message: what to fix (from the judging code), coloured by the last verdict
        label = self.outcome.label if self.outcome else "idle"
        color = VERDICT_COLORS.get(label, white)
        pygame.draw.rect(scene, (10, 12, 24), (0, self.h - 64, self.w, 64))
        pygame.draw.rect(scene, color, (0, self.h - 64, self.w, 4))
        message = state.message.replace(" +1 step", "")      # Climb wording
        msg = f["big"].render(message, True, color)
        if msg.get_width() > self.w - 32:
            msg = f["mid"].render(message, True, color)
        scene.blit(msg, (16, self.h - 50))
