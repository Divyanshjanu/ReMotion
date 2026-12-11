"""
ReMotion arcade - Laser dodge (squat).

A turret fires a laser at head height; squatting ducks the cyber ninja under it.
Good rep = clean dodge, not far enough = hit, form off = graze, cheat (leaning) = foul.
"""
import math
import random

from game.arcade.art import Painter, cached, glow_spot, to_surface, vertical_gradient
from game.arcade.base import IMPACT_S, ArcadeGame

FRAMES = 17                       # pre-rendered squat depths 0..1
SPRITE_W, SPRITE_H = 300, 300
ANKLE = (120, 285)                # where the front ankle sits inside a sprite
CYAN, NAVY, DARK, RED = "#22d3ee", "#334155", "#0f172a", "#e11d48"


def side_joints(b, gx=ANKLE[0], gy=ANKLE[1], s=1.0):
    """Side view (facing right). b = 0 standing .. 1 deep squat. Same model as the preview."""
    a1, a2 = b * .75, b * 1.25
    knee = (gx + math.sin(a1) * 62 * s, gy - math.cos(a1) * 62 * s)
    hip = (knee[0] - math.sin(a2) * 62 * s, knee[1] - math.cos(a2) * 62 * s)
    tl = b * .55
    sh = (hip[0] + math.sin(tl) * 80 * s, hip[1] - math.cos(tl) * 80 * s)
    head = (sh[0] + math.sin(tl) * 30 * s, sh[1] - math.cos(tl) * 30 * s)
    aa = .25 + b * 1.2
    el = (sh[0] + math.sin(aa) * 36 * s, sh[1] + math.cos(aa) * 36 * s)
    hand = (el[0] + math.sin(aa + .5) * 34 * s, el[1] + math.cos(aa + .5) * 34 * s)
    return dict(ank=(gx, gy), knee=knee, hip=hip, sh=sh, head=head, el=el, hand=hand, tl=tl)


def paint_ninja(b):
    j = side_joints(b)
    p = Painter(SPRITE_W, SPRITE_H)
    ank, knee, hip, sh, head, el, hand, tl = (j[k] for k in ("ank", "knee", "hip", "sh", "head", "el", "hand", "tl"))
    neck = (sh[0] + math.sin(tl) * 10, sh[1] - math.cos(tl) * 10)
    # scarf trailing behind
    p.line([neck, (neck[0] - 40, neck[1] + 8), (neck[0] - 72, neck[1] - 4), (neck[0] - 104, neck[1] + 10)], 8, RED, glow=True)
    p.line([(neck[0], neck[1] + 4), (neck[0] - 34, neck[1] + 18), (neck[0] - 64, neck[1] + 16), (neck[0] - 86, neck[1] + 30)], 5, RED)
    # back leg and arm (darker)
    bk, ba = (knee[0] - 12, knee[1] + 2), (ank[0] - 14, ank[1])
    p.limb((hip[0] - 6, hip[1]), bk, 24, 20, "#1e293b")
    p.limb(bk, ba, 20, 16, "#1e293b")
    p.rect(ba[0] - 8, ba[1] - 8, 30, 12, "#0b1220", 5)
    p.limb(sh, (el[0] - 8, el[1]), 16, 14, "#1e293b")
    # torso with a glowing stripe and a red belt
    p.limb(hip, sh, 30, 40, NAVY)
    mid = ((hip[0] + sh[0]) / 2, (hip[1] + sh[1]) / 2)
    p.line([((hip[0] * 3 + sh[0]) / 4 + 4, (hip[1] * 3 + sh[1]) / 4), (mid[0] + 10, mid[1] - 18)], 3, CYAN, glow=True)
    p.line([(hip[0] - 14, hip[1] + 2), (hip[0] + 14, hip[1] - 2)], 8, RED)
    # front leg, glowing knee, boot
    p.limb(hip, knee, 28, 22, NAVY)
    p.limb(knee, ank, 22, 17, NAVY)
    p.light(knee, 4, CYAN)
    p.rect(ank[0] - 9, ank[1] - 9, 34, 13, DARK, 6)
    p.line([(ank[0] - 5, ank[1] + 1), (ank[0] + 20, ank[1] + 1)], 2, CYAN, glow=True)
    # head: hood with a glowing visor
    p.ball(head, 19, "#475569")
    ca, sa = math.cos(tl), math.sin(tl)
    rot = lambda dx, dy: (head[0] + dx * ca - dy * sa, head[1] + dx * sa + dy * ca)
    p.poly([rot(-18, -6), rot(-30, -2), rot(-24, 14), rot(-10, 10)], "#0b1220", outline=False)
    p.line([rot(4, -3), rot(19, -3)], 6, CYAN, glow=True)
    # front arm and glove
    p.limb(sh, el, 17, 15, "#475569")
    p.limb(el, hand, 15, 13, "#475569")
    p.ball(hand, 8, "#94a3b8")
    return p.image(), j


def paint_background(w, h, ground):
    sky = vertical_gradient(w, h, [(0, "#090118"), (.62, "#3b0a57"), (.63, "#12021f"), (1, "#050010")])
    horizon = int(h * .63) - 4
    sun = (int(w * .66), horizon)
    sky = glow_spot(sky, sun, 170, "#ff5aa8", 170)
    from PIL import ImageDraw
    d = ImageDraw.Draw(sky)
    rnd = random.Random(7)
    for _ in range(70):
        x, y = rnd.randrange(w), rnd.randrange(int(h * .5))
        d.point((x, y), fill=(255, 255, 255, rnd.randrange(90, 230)))
    for i in range(80):                                     # sun: yellow to pink, with stripes
        y = sun[1] - 80 + i
        half = int(math.sqrt(max(0, 80 ** 2 - (80 - i) ** 2)))
        k = i / 80
        col = (int(253 + (255 - 253) * k), int(224 + (45 - 224) * k), int(71 + (149 - 71) * k), 255)
        d.line([(sun[0] - half, y), (sun[0] + half, y)], fill=col)
    for i in range(6):
        y = sun[1] - 12 - i * 12
        d.rectangle([sun[0] - 85, y, sun[0] + 85, y + 2 + i * .7], fill=(59, 10, 87, 255))
    for i in range(24):                                     # skyline with lit windows
        bx = (i * 61) % (w + 80) - 40
        bh = 20 + (i * 37) % 64
        d.rectangle([bx, horizon - bh, bx + 34, horizon], fill=(26, 6, 51, 255))
        if i % 2:
            d.rectangle([bx + 8, horizon - bh + 8, bx + 12, horizon - bh + 11], fill=(255, 95, 168, 255))
    d.rectangle([0, horizon, w, h], fill=(18, 2, 31, 255))
    return sky, horizon


def paint_turret():
    p = Painter(110, 90)
    p.rect(30, 8, 76, 70, "#334155", 12)
    p.rect(4, 32, 34, 18, "#1e293b", 4)
    p.light((76, 30), 6, "#ff2d6f")
    p.light_rect(6, 37, 14, 8, "#ff2d6f")
    return p.image()


def paint_beam(length=220):
    p = Painter(length, 40)
    p.line([(10, 20), (length - 10, 20)], 9, "#ff2d6f", glow=True)
    p.line([(10, 20), (length * .6, 20)], 3, "#ffffff")
    img = p.image()
    # fade the tail
    px = img.load()
    for x in range(img.size[0]):
        k = 1 - x / img.size[0]
        for y in range(img.size[1]):
            r, g, b, a = px[x, y]
            px[x, y] = (r, g, b, int(a * (0.25 + 0.75 * k)))
    return img


class LaserDodge(ArcadeGame):
    title = "Laser dodge"
    accent = (34, 211, 238)
    banners = {"correct": "DODGE!", "incorrect": "HIT!", "form": "GRAZE", "cheat": "FOUL"}
    start_message = "Squat to duck under the laser!"

    def load(self):
        steps = [i / (FRAMES - 1) for i in range(FRAMES)]
        self.frames = [to_surface(cached(f"ninja_{i}", __file__, lambda b=b: paint_ninja(b)[0]))
                       for i, b in enumerate(steps)]
        self.joints = [side_joints(b) for b in steps]
        self.horizon = int(self.h * .63) - 4
        self.bg = to_surface(cached(f"laser_bg_{self.w}x{self.h}", __file__,
                                    lambda: paint_background(self.w, self.h, self.ground)[0]))
        self.turret = to_surface(cached("turret", __file__, paint_turret))
        self.beam = to_surface(cached("beam", __file__, paint_beam))
        self.px = 150                            # where the ninja's front ankle stands
        self.beam_y = self.ground - 214         # head height when standing

    def frame_index(self, p):
        return max(0, min(FRAMES - 1, round(p * (FRAMES - 1))))

    def head_pos(self, p):
        j = self.joints[self.frame_index(p)]
        return (self.px + j["head"][0] - ANKLE[0], self.ground + j["head"][1] - ANKLE[1])

    def impact(self, label):
        hx, hy = self.head_pos(self.outcome.p_best if self.outcome else 0)
        if label == "correct":
            self.fx.burst(self.px + 30, self.beam_y, (34, 211, 238), 22, 160, 0)
        elif label == "form":
            self.fx.burst(hx, hy, (251, 146, 60), 26, 220)
        else:
            self.fx.ring(hx, hy, (255, 45, 111))
            self.fx.burst(hx, hy, (255, 255, 255), 10, 380, 0)
            self.fx.burst(hx, hy, (255, 45, 111), 50, 320)

    def draw_world(self, scene, now, p):
        import pygame
        scene.blit(self.bg, (0, 0))
        # moving floor grid (perspective)
        hz, w, h = self.horizon, self.w, self.h - 64
        for i in range(-16, 17):
            pygame.draw.aaline(scene, (150, 40, 120), (w / 2 + i * 18, hz), (w / 2 + i * 150, h))
        for i in range(10):
            k = ((i + (now * 0.8) % 1) / 10)
            y = hz + (h - hz) * k * k
            c = int(60 + 150 * k)
            pygame.draw.line(scene, (c, 30, int(c * .7)), (0, y), (w, y))
        # turret (charging glow while waiting for a rep)
        tx, ty = self.w - 110, self.beam_y - 45
        scene.blit(self.turret, (tx, ty))
        pulse = 0.5 + 0.5 * math.sin(now * 6)
        dot = self.glow_dot((255, 45, 111), int(4 + 3 * pulse))
        scene.blit(dot, (tx + 13 - dot.get_width() / 2, self.beam_y - dot.get_height() / 2),
                   special_flags=pygame.BLEND_ADD)
        # shadow + ninja
        sh = pygame.Surface((140, 24), pygame.SRCALPHA)
        pygame.draw.ellipse(sh, (0, 0, 0, 120), (0, 0, 140, 24))
        scene.blit(sh, (self.px - 60, self.ground - 10))
        sprite = self.frames[self.frame_index(p)]
        lean = self.leaning(now)
        if lean:
            sprite = pygame.transform.rotate(sprite, -lean)
        scene.blit(sprite, (self.px - ANKLE[0] - (sprite.get_width() - SPRITE_W) / 2,
                            self.ground - ANKLE[1] - (sprite.get_height() - SPRITE_H) / 2))
        # the laser shot: leaves the turret, reaches the ninja at IMPACT_S
        o = self.outcome
        if o is not None:
            t = o.t(now)
            fire = IMPACT_S - 0.25
            if t >= fire:
                k = (t - fire) / 0.25
                x = tx + 4 - (tx + 4 - self.px - 20) * k
                hit = o.label in ("incorrect", "cheat")
                if not (hit and t > IMPACT_S):
                    scene.blit(self.beam, (x, self.beam_y - 20), special_flags=pygame.BLEND_ADD)
            if t < fire + 0.05 and t >= fire - 0.1:
                flash = self.glow_dot((255, 45, 111), 12)
                scene.blit(flash, (tx + 13 - flash.get_width() / 2, self.beam_y - flash.get_height() / 2),
                           special_flags=pygame.BLEND_ADD)
