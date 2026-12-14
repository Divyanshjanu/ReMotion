"""
ReMotion arcade - sprite painter.

The characters are drawn ONCE at start-up with Pillow (3x supersampled, so edges are
smooth, plus a soft glow layer), then turned into pygame surfaces. During the game only
these ready images are blitted, which is cheap: on the Raspberry Pi the camera and the
pose model already use most of the CPU (about 6-7 frames per second).
"""
import hashlib
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

SS = 3  # supersampling factor


def rgba(color, alpha=255):
    if isinstance(color, str):
        color = color.lstrip("#")
        color = tuple(int(color[i:i + 2], 16) for i in (0, 2, 4))
    return tuple(color[:3]) + (alpha,)


def shade(color, k):
    """k > 0 lightens, k < 0 darkens."""
    r, g, b, a = rgba(color)
    if k >= 0:
        return (int(r + (255 - r) * k), int(g + (255 - g) * k), int(b + (255 - b) * k), a)
    return (int(r * (1 + k)), int(g * (1 + k)), int(b * (1 + k)), a)


class Painter:
    """Draws in normal (1x) coordinates on a 3x canvas; glow shapes also go on a blurred layer."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.img = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
        self.glow = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
        self.d, self.g = ImageDraw.Draw(self.img), ImageDraw.Draw(self.glow)

    @staticmethod
    def _s(p):
        return (p[0] * SS, p[1] * SS)

    def _capsule(self, draw, a, b, w1, w2, fill):
        ax, ay = self._s(a)
        bx, by = self._s(b)
        w1, w2 = w1 * SS / 2, w2 * SS / 2
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / length, dx / length
        draw.polygon([(ax + nx * w1, ay + ny * w1), (bx + nx * w2, by + ny * w2),
                      (bx - nx * w2, by - ny * w2), (ax - nx * w1, ay - ny * w1)], fill=fill)
        draw.ellipse([ax - w1, ay - w1, ax + w1, ay + w1], fill=fill)
        draw.ellipse([bx - w2, by - w2, bx + w2, by + w2], fill=fill)

    def limb(self, a, b, w1, w2, color, light=0.35):
        """Tapered limb with a dark outline and a light stripe on one side (simple shading)."""
        self._capsule(self.d, a, b, w1 + 3, w2 + 3, shade(color, -0.65))
        self._capsule(self.d, a, b, w1, w2, rgba(color))
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy) or 1.0
        off = (-dy / length * w1 * 0.22, dx / length * w1 * 0.22)
        self._capsule(self.d, (a[0] + off[0], a[1] + off[1]), (b[0] + off[0], b[1] + off[1]),
                      w1 * 0.35, w2 * 0.35, shade(color, light)[:3] + (150,))

    def ball(self, c, r, color, light=0.45):
        x, y = self._s(c)
        R = r * SS
        self.d.ellipse([x - R - 4, y - R - 4, x + R + 4, y + R + 4], fill=shade(color, -0.65))
        self.d.ellipse([x - R, y - R, x + R, y + R], fill=rgba(color))
        hx, hy, hr = x - R * 0.3, y - R * 0.35, R * 0.45
        self.d.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=shade(color, light)[:3] + (140,))

    def poly(self, pts, color, outline=True):
        pts = [self._s(p) for p in pts]
        if outline:
            self.d.polygon(pts, fill=rgba(color), outline=shade(color, -0.65), width=SS * 2)
        else:
            self.d.polygon(pts, fill=rgba(color))

    def rect(self, x, y, w, h, color, radius=0):
        self.d.rounded_rectangle([x * SS, y * SS, (x + w) * SS, (y + h) * SS], radius=radius * SS,
                                 fill=rgba(color), outline=shade(color, -0.6), width=SS * 2)

    def line(self, pts, width, color, glow=False):
        pts = [self._s(p) for p in pts]
        self.d.line(pts, fill=rgba(color), width=int(width * SS), joint="curve")
        for p in (pts[0], pts[-1]):
            r = width * SS / 2
            self.d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=rgba(color))
        if glow:
            self.g.line(pts, fill=rgba(color, 220), width=int(width * SS * 2.5), joint="curve")

    def light(self, c, r, color):
        """A glowing dot (eyes, joints, cores): white centre, coloured halo."""
        x, y = self._s(c)
        R = r * SS
        self.g.ellipse([x - R * 3, y - R * 3, x + R * 3, y + R * 3], fill=rgba(color, 200))
        self.d.ellipse([x - R, y - R, x + R, y + R], fill=rgba(color))
        self.d.ellipse([x - R * .45, y - R * .45, x + R * .45, y + R * .45], fill=(255, 255, 255, 230))

    def light_rect(self, x, y, w, h, color):
        self.g.rounded_rectangle([(x - 4) * SS, (y - 4) * SS, (x + w + 4) * SS, (y + h + 4) * SS],
                                 radius=6 * SS, fill=rgba(color, 220))
        self.d.rounded_rectangle([x * SS, y * SS, (x + w) * SS, (y + h) * SS], radius=2 * SS, fill=rgba(color))

    def image(self):
        """Final 1x RGBA image: blurred glow underneath, sharp drawing on top."""
        glow = self.glow.filter(ImageFilter.GaussianBlur(5 * SS))
        out = Image.alpha_composite(glow, self.img)
        return out.resize((self.w, self.h), Image.LANCZOS)


def cache_dir():
    """Where drawn sprites are kept between runs (REMOTION_SPRITE_CACHE=0 turns it off)."""
    if os.environ.get("REMOTION_SPRITE_CACHE", "1") == "0":
        return None
    return Path(os.environ.get("REMOTION_CACHE", Path.home() / ".cache" / "remotion")) / "arcade"


def _code_hash(*files):
    h = hashlib.md5()
    for f in (__file__,) + files:
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:10]


def cached(name, source_file, make):
    """
    make() draws a Pillow image. The first run saves it as PNG; later runs load the PNG
    (drawing all frames takes seconds on the Pi, loading them a fraction of that).
    The file name holds a hash of the drawing code, so changed code draws fresh images.
    """
    folder = cache_dir()
    if folder is None:
        return make()
    path = folder / f"{name}_{_code_hash(source_file)}.png"
    if path.exists():
        try:
            with Image.open(path) as img:
                return img.convert("RGBA")
        except (OSError, ValueError, SyntaxError):   # broken or half-written file: draw it again
            pass
    img = make()
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.png")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        img.save(tmp)
        os.replace(tmp, path)                      # whole file or nothing: no half-written PNG
    except OSError:
        tmp.unlink(missing_ok=True)                # read-only disk: just keep it in memory
    return img


def to_surface(img):
    """Pillow RGBA image -> pygame surface with per-pixel alpha."""
    import pygame
    surf = pygame.image.frombytes(img.tobytes(), img.size, "RGBA")
    return surf.convert_alpha() if pygame.display.get_init() and pygame.display.get_surface() else surf


def vertical_gradient(w, h, stops):
    """Background gradient as a Pillow image. stops: [(0..1, color), ...]."""
    img = Image.new("RGB", (1, h))
    px = img.load()
    for y in range(h):
        k = y / max(1, h - 1)
        for (k0, c0), (k1, c1) in zip(stops, stops[1:]):
            if k0 <= k <= k1:
                t = (k - k0) / max(1e-6, k1 - k0)
                a, b = rgba(c0), rgba(c1)
                px[0, y] = tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))
                break
    return img.resize((w, h)).convert("RGBA")


def glow_spot(img, c, r, color, alpha=200):
    """Soft radial light painted onto a background image."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=rgba(color, alpha))
    layer = layer.filter(ImageFilter.GaussianBlur(r / 2.2))
    return Image.alpha_composite(img, layer)
