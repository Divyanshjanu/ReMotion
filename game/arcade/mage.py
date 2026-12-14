"""
ReMotion arcade - Lightning mage (arm raise to the side).

A drone hovers at shoulder height; raising the arm casts lightning along the arm.
Good rep = full raise, the bolt destroys the drone. Not far enough = the weak bolt
goes down along the arm and the drone zaps back. Form off = partial hit (the drone
smokes). Cheat (shrug or lean) = the spell fizzles and the drone zaps back.
The arm on screen follows the real shoulder angle.
"""
import math
import random

from game.arcade.art import Painter, cached, glow_spot, to_surface, vertical_gradient
from game.arcade.base import IMPACT_S, ArcadeGame

ARM_STEP = 5                      # pre-rendered arm angles: 0, 5, ... 130 degrees
ARM_MAX = 130
SPRITE_W, SPRITE_H = 320, 360
FEET = (120, 340)                 # where the feet sit inside a sprite
PURPLE, CYAN, GOLD = "#7c3aed", "#38bdf8", "#fbbf24"


def front_joints(arm_deg, gx=FEET[0], gy=FEET[1]):
    """Front view, the casting (left) arm on the right of the picture. Same model as the preview."""
    hy = gy - 128
    neck = (gx, hy - 88)
    sh_l, sh_r = (neck[0] - 28, neck[1] + 8), (neck[0] + 28, neck[1] + 8)
    a = math.radians(arm_deg)
    el = (sh_r[0] + math.sin(a) * 44, sh_r[1] + math.cos(a) * 44)
    hand = (el[0] + math.sin(a) * 42, el[1] + math.cos(a) * 42)
    el_l, hand_l = (sh_l[0] - 6, sh_l[1] + 44), (sh_l[0] - 8, sh_l[1] + 84)
    head = (neck[0], neck[1] - 26)
    return dict(hip=(gx, hy), neck=neck, sh_l=sh_l, sh_r=sh_r, el=el, hand=hand, el_l=el_l,
                hand_l=hand_l, head=head, gy=gy)


def paint_mage(arm_deg):
    j = front_joints(arm_deg)
    p = Painter(SPRITE_W, SPRITE_H)
    hip, neck, sh_l, sh_r, el, hand, el_l, hand_l, head, gy = (j[k] for k in (
        "hip", "neck", "sh_l", "sh_r", "el", "hand", "el_l", "hand_l", "head", "gy"))
    # cape behind
    p.poly([(sh_l[0] - 6, sh_l[1] - 4), (sh_r[0] + 6, sh_r[1] - 4), (sh_r[0] + 46, gy), (sh_l[0] - 50, gy)],
           "#2e1065", outline=False)
    # staff in the other hand, glowing crystal on top
    sx = hand_l[0] - 6
    p.line([(sx, gy), (sx + 4, head[1] - 46)], 7, "#78350f")
    top = (sx + 4, head[1] - 60)
    p.poly([(top[0], top[1] - 20), (top[0] + 10, top[1]), (top[0], top[1] + 18), (top[0] - 10, top[1])], "#a78bfa")
    p.light(top, 5, "#c4b5fd")
    # robe
    p.poly([sh_l, sh_r, (sh_r[0] + 18, hip[1]), (sh_r[0] + 34, gy), (sh_l[0] - 30, gy), (sh_l[0] - 14, hip[1])], PURPLE)
    p.line([(sh_r[0] + 30, gy - 4), (sh_l[0] - 26, gy - 4)], 3, GOLD)
    p.line([(neck[0], neck[1] + 10), (neck[0] + 4, gy - 6)], 3, GOLD)
    p.rect(hip[0] - 34, hip[1] - 6, 68, 8, GOLD, 2)
    # arm holding the staff
    p.limb(sh_l, el_l, 20, 22, PURPLE)
    p.limb(el_l, hand_l, 22, 26, PURPLE)
    p.ball(hand_l, 7, "#fde68a")
    # hood with a dark face and glowing eyes
    p.ball(head, 22, "#4c1d95")
    p.poly([(head[0] - 24, head[1] + 6), (head[0] - 22, head[1] - 24), (head[0] + 8, head[1] - 54),
            (head[0] + 6, head[1] - 26), (head[0] + 24, head[1] + 6)], "#6d28d9")
    p.ball(head, 14, "#05010d", light=0.05)
    p.light((head[0] - 6, head[1] + 1), 2.5, "#7dd3fc")
    p.light((head[0] + 6, head[1] + 1), 2.5, "#7dd3fc")
    # casting arm: wide sleeve, rune bracelet, hand
    p.limb(sh_r, el, 20, 22, "#8b5cf6")
    p.limb(el, hand, 22, 30, "#8b5cf6")
    wrist = (el[0] + (hand[0] - el[0]) * .7, el[1] + (hand[1] - el[1]) * .7)
    p.light(wrist, 4, CYAN)
    p.ball(hand, 8, "#fde68a")
    return p.image(), j


def paint_drone():
    p = Painter(130, 90)
    c = (65, 50)
    for side in (-1, 1):
        p.line([c, (c[0] + side * 46, c[1] - 14)], 6, "#475569")
    p.ball(c, 30, "#64748b")
    p.ball((c[0] - 10, c[1] + 2), 14, "#0f172a", light=0.1)
    p.light((c[0] - 10, c[1] + 2), 8, "#ef4444")
    return p.image()


def paint_background(w, h, ground):
    from PIL import ImageDraw
    sky = vertical_gradient(w, h, [(0, "#020412"), (.7, "#141c45"), (.72, "#232c63"), (1, "#070a1c")])
    sky = glow_spot(sky, (int(w * .8), 80), 110, "#e2e8ff", 120)
    d = ImageDraw.Draw(sky)
    rnd = random.Random(3)
    for _ in range(90):
        d.point((rnd.randrange(w), rnd.randrange(int(h * .6))), fill=(200, 210, 255, rnd.randrange(80, 230)))
    mx, my = int(w * .8), 80
    d.ellipse([mx - 32, my - 32, mx + 32, my + 32], fill=(226, 232, 240, 255))
    d.ellipse([mx - 18, my - 14, mx - 6, my - 2], fill=(203, 213, 225, 255))
    d.ellipse([mx + 6, my + 8, mx + 14, my + 16], fill=(203, 213, 225, 255))
    pts = [(0, ground - 50)] + [(i * 60, ground - 70 - (i * 37) % 55) for i in range(w // 60 + 2)] + [(w, ground), (0, ground)]
    d.polygon(pts, fill=(11, 17, 48, 255))
    for x, hgt in ((int(w * .62), 150), (int(w * .72), 110), (int(w * .92), 140)):   # ruined pillars
        d.rectangle([x, ground - hgt, x + 30, ground], fill=(22, 29, 69, 255))
        d.rectangle([x - 6, ground - hgt - 10, x + 36, ground - hgt], fill=(22, 29, 69, 255))
    d.rectangle([0, ground, w, h], fill=(27, 35, 80, 255))
    return sky


def paint_rune(r=110):
    p = Painter(r * 2 + 40, 60)
    cx, cy = r + 20, 30
    for rad, wdt in ((r, 4), (r * .76, 2.5)):
        pts = [(cx + math.cos(t) * rad, cy + math.sin(t) * rad * .18) for t in [i * math.tau / 60 for i in range(61)]]
        p.line(pts, wdt, "#a78bfa", glow=True)
    return p.image()


class LightningMage(ArcadeGame):
    title = "Lightning mage"
    accent = (167, 139, 250)
    banners = {"correct": "DRONE DESTROYED", "incorrect": "WEAK CAST", "form": "PARTIAL HIT", "cheat": "FIZZLE"}
    start_message = "Raise your arm to cast lightning!"

    def load(self):
        degs = range(0, ARM_MAX + 1, ARM_STEP)
        self.frames = {d: to_surface(cached(f"mage_{d}", __file__, lambda d=d: paint_mage(d)[0])) for d in degs}
        self.joints = {d: front_joints(d) for d in degs}
        self.bg = to_surface(cached(f"mage_bg_{self.w}x{self.h}", __file__,
                                    lambda: paint_background(self.w, self.h, self.ground)))
        self.drone = to_surface(cached("drone", __file__, paint_drone))
        self.rune = to_surface(cached("rune", __file__, paint_rune))
        self.px = 170                                    # where the mage stands (feet centre)
        self.drone_home = (self.w - 120, None)
        self.drone_dx = 0.0
        self.zap_until = 0.0
        self.target = None

    # p (0 rest .. 1 target) -> the arm angle actually drawn
    def arm_angle(self, p):
        target = self.target if self.target is not None else 90.0
        return max(0.0, min(ARM_MAX, self.rest() + p * (target - self.rest())))

    def joint(self, deg, name):
        key = int(round(deg / ARM_STEP) * ARM_STEP)
        x, y = self.joints[max(0, min(ARM_MAX, key))][name]
        return (self.px + x - FEET[0], self.ground + y - FEET[1])

    def update(self, now, angle, target):
        self.target = target
        return super().update(now, angle, target)

    def drone_pos(self, now):
        sh = self.joint(90, "hand")
        return (self.drone_home[0] + self.drone_dx, sh[1] + math.sin(now * 2.2) * 8)

    def impact(self, label):
        now = self.last or 0.0
        dx, dy = self.drone_pos(now)
        if label == "correct":
            self.fx.ring(dx, dy, (125, 211, 252), 520)
            self.fx.burst(dx, dy, (255, 255, 255), 14, 420, 0)
            self.fx.burst(dx, dy, (125, 211, 252), 60, 360)
            self.drone_gone_until = now + 1.1
        elif label == "form":
            self.fx.burst(dx - 20, dy, (251, 191, 36), 24, 240)
            self.drone_dx = 30.0
        else:
            self.zap_until = now + 0.35
            hx, hy = self.joint(self.arm_angle(0.2), "neck")
            self.fx.burst(hx, hy, (244, 63, 94), 40, 300)
            if label == "cheat":
                h = self.joint(self.arm_angle(self.outcome.p_best if self.outcome else 0), "hand")
                self.fx.burst(h[0], h[1], (148, 163, 184), 18, 120)

    def draw_world(self, scene, now, p):
        import pygame
        scene.blit(self.bg, (0, 0))
        scene.blit(self.rune, (self.px - self.rune.get_width() / 2, self.ground - 18), special_flags=pygame.BLEND_ADD)
        # knock-back fades by time, not by frame, so it looks the same at 5 fps (Pi) and 30 fps
        last = getattr(self, "_drone_t", None)
        dt = 0.0 if last is None else max(0.0, min(0.5, now - last))
        self._drone_t = now
        self.drone_dx *= 0.97 ** (dt * 30)
        # drone (hidden for a moment after it is destroyed)
        dx, dy = self.drone_pos(now)
        if now >= getattr(self, "drone_gone_until", 0):
            scene.blit(self.drone, (dx - 65, dy - 50))
            spin = abs(math.cos(now * 40)) * 26 + 4
            for side in (-1, 1):
                pygame.draw.ellipse(scene, (203, 213, 225), (dx + side * 46 - spin, dy - 22, spin * 2, 7), 1)
            if self.drone_dx > 3:
                for i in range(3):
                    r = 6 + i * 2
                    pygame.draw.circle(scene, (110, 110, 120), (int(dx + 14 + i * 6), int(dy - 34 - (now * 40 + i * 12) % 30)), r)
        # mage (arm follows the shoulder angle; leans on a cheat replay)
        deg = self.arm_angle(p)
        key = int(round(deg / ARM_STEP) * ARM_STEP)
        sprite = self.frames[max(0, min(ARM_MAX, key))]
        lean = self.leaning(now)
        if lean:
            sprite = pygame.transform.rotate(sprite, lean)
        scene.blit(self.shadow(150, 26), (self.px - 75, self.ground - 12))
        scene.blit(sprite, (self.px - FEET[0] - (sprite.get_width() - SPRITE_W) / 2,
                            self.ground - FEET[1] - (sprite.get_height() - SPRITE_H) / 2))
        hand = self.joint(deg, "hand")
        if p > 0.05:
            orb = self.glow_dot((56, 189, 248), int(3 + 5 * p))
            scene.blit(orb, (hand[0] - orb.get_width() / 2, hand[1] - orb.get_height() / 2), special_flags=pygame.BLEND_ADD)
        # the spell, during the replay
        o = self.outcome
        if o is not None and IMPACT_S - 0.12 <= o.t(now) <= IMPACT_S + 0.25 and o.label != "cheat":
            a = math.radians(deg)
            if o.label == "correct":
                end = (dx - 12, dy)
            elif o.label == "form":
                end = (dx - 10, dy - 40)
            else:
                end = (hand[0] + math.sin(a) * 160, hand[1] + math.cos(a) * 160)
            self.bolt(scene, hand, end, now, weak=o.label == "incorrect")
        if now < self.zap_until:
            neck = self.joint(deg, "neck")
            self.bolt(scene, (dx - 20, dy + 6), neck, now, color=(244, 63, 94))

    def bolt(self, scene, start, end, now, weak=False, color=(56, 189, 248)):
        import pygame
        rnd = random.Random(int(now * 30))
        pts = [start]
        for i in range(1, 12):
            k = i / 12
            pts.append((start[0] + (end[0] - start[0]) * k + rnd.uniform(-10, 10),
                        start[1] + (end[1] - start[1]) * k + rnd.uniform(-22, 22)))
        pts.append(end)
        glow = self.overlay() if scene.get_size() == (self.w, self.h) else \
            pygame.Surface(scene.get_size(), pygame.SRCALPHA)
        glow.fill((0, 0, 0, 0))
        pygame.draw.lines(glow, color + (90,), False, pts, 3 if weak else 12)
        scene.blit(glow, (0, 0), special_flags=pygame.BLEND_ADD)
        pygame.draw.lines(scene, (240, 249, 255), False, pts, 1 if weak else 3)
