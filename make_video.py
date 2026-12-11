#!/usr/bin/env python3
"""ASTRAL AGE — One Minute of Star Magic.

Generates the whole pilot from scratch, deterministically (seeded):
eight hand-composed 80s New Age space-magic scenes drawn with PIL/numpy
(nebula skies, chrome geometry, glowing sigils, a hooded traveller who
opens and closes the film), slow camera moves + crossfades, and an
original synth-pad score synthesised in numpy. Encoded with ffmpeg to
a vertical 720x1280 H.264 + AAC video.mp4 (48 seconds).

Usage:  python3 make_video.py
Needs:  Pillow, numpy, ffmpeg on PATH.
"""
import math
import os
import subprocess
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SEED = 19861111
W, H = 720, 1280            # output frame
BW, BH = 880, 1564          # scene canvas (camera crops inside it)
FPS = 24
SCENE_S = 6.0
N_SCENES = 8
DURATION = SCENE_S * N_SCENES
HERE = os.path.dirname(os.path.abspath(__file__))

SERIF = "/usr/share/fonts/truetype/noto/NotoSerifDisplay-Bold.ttf"
SERIF_MED = "/usr/share/fonts/truetype/noto/NotoSerifDisplay-Medium.ttf"
SANS = "/usr/share/fonts/truetype/noto/NotoSansDisplay-Light.ttf"
SANS_MED = "/usr/share/fonts/truetype/noto/NotoSansDisplay-Medium.ttf"
for _p in (SERIF, SERIF_MED, SANS, SANS_MED):
    if not os.path.exists(_p):  # portable fallback
        SERIF = SERIF_MED = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
        SANS = SANS_MED = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        break


def font(path, size):
    return ImageFont.truetype(path, int(size))


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    return tuple(int(lerp(a, b, t)) for a, b in zip(c1, c2))


def vgrad(w, h, stops):
    """Vertical multi-stop gradient. stops = [(pos0..1, (r,g,b)), ...]"""
    ys = np.linspace(0, 1, h)
    cols = np.zeros((h, 3), dtype=np.float64)
    for i in range(len(stops) - 1):
        p0, c0 = stops[i]
        p1, c1 = stops[i + 1]
        m = (ys >= p0) & (ys <= p1)
        t = np.clip((ys[m] - p0) / max(p1 - p0, 1e-9), 0, 1)
        for ch in range(3):
            cols[m, ch] = c0[ch] + (c1[ch] - c0[ch]) * t
    cols[ys < stops[0][0]] = stops[0][1]
    cols[ys > stops[-1][0]] = stops[-1][1]
    arr = np.repeat(cols[:, None, :], w, axis=1)
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def screen(base, layer):
    """Screen-blend an RGB layer over base (both PIL images)."""
    a = np.asarray(base).astype(np.float64) / 255.0
    b = np.asarray(layer).astype(np.float64) / 255.0
    out = 1.0 - (1.0 - a) * (1.0 - b)
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8), "RGB")


def nebula(img, rng, palette, n=26, alpha=90, y_range=(0.0, 0.85)):
    layer = Image.new("RGB", img.size, (0, 0, 0))
    d = ImageDraw.Draw(layer)
    w, h = img.size
    for _ in range(n):
        cx, cy = rng.uniform(-0.1, 1.1) * w, rng.uniform(*y_range) * h
        rx, ry = rng.uniform(90, 340), rng.uniform(50, 200)
        c = palette[rng.integers(len(palette))]
        a = alpha * rng.uniform(0.35, 1.0)
        d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry],
                  fill=tuple(int(v * a / 255) for v in c))
    layer = layer.filter(ImageFilter.GaussianBlur(70))
    return screen(img, layer)


def stars(img, rng, n=420, bright=255, y_max=1.0):
    d = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    for _ in range(n):
        x, y = rng.uniform(0, w), rng.uniform(0, h * y_max)
        r = rng.choice([0.8, 1.1, 1.6, 2.4], p=[0.55, 0.28, 0.12, 0.05])
        tint = [(255, 255, 255), (190, 225, 255), (255, 230, 190),
                (255, 200, 240)][rng.integers(4)]
        a = int(rng.uniform(90, bright))
        d.ellipse([x - r, y - r, x + r, y + r], fill=tint + (a,))
        if r > 2.0:  # sparkle cross on the brightest
            L = r * 5
            d.line([x - L, y, x + L, y], fill=tint + (70,), width=1)
            d.line([x, y - L, x, y + L], fill=tint + (70,), width=1)
    return img


def glow_dot(img, cx, cy, r, color, strength=1.0):
    layer = Image.new("RGB", img.size, (0, 0, 0))
    d = ImageDraw.Draw(layer)
    for rr, a in [(r * 3.2, 0.16), (r * 2.0, 0.30), (r * 1.15, 0.55)]:
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                  fill=tuple(int(v * a * strength) for v in color))
    layer = layer.filter(ImageFilter.GaussianBlur(r * 0.55))
    img = screen(img, layer)
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([cx - r * 0.55, cy - r * 0.55, cx + r * 0.55, cy + r * 0.55],
              fill=(255, 255, 255, 235))
    return img


def sigil(img, cx, cy, r, color, rng, width=3, alpha=220, spokes=12):
    """Glowing magic circle: rings, tick runes, inner polygon, glyphs."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for rr, wdt in [(r, width), (r * 0.93, max(1, width - 1)),
                    (r * 0.68, width), (r * 0.30, max(1, width - 1))]:
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                  outline=color + (alpha,), width=wdt)
    for i in range(spokes * 3):  # rune ticks between the outer rings
        a = 2 * math.pi * i / (spokes * 3)
        long_tick = (i % 3 == 0)
        r0, r1 = r * 0.93, r * (1.0 if long_tick else 0.975)
        d.line([cx + r0 * math.cos(a), cy + r0 * math.sin(a),
                cx + r1 * math.cos(a), cy + r1 * math.sin(a)],
               fill=color + (alpha,), width=max(1, width - 1))
    pts = [(cx + r * 0.68 * math.cos(-math.pi / 2 + 2 * math.pi * i / spokes),
            cy + r * 0.68 * math.sin(-math.pi / 2 + 2 * math.pi * i / spokes))
           for i in range(spokes)]
    d.polygon(pts, outline=color + (int(alpha * 0.8),), width=max(1, width - 1))
    for i in range(spokes):  # glyph diamonds on the inner ring
        a = 2 * math.pi * i / spokes + 0.26
        gx, gy = cx + r * 0.80 * math.cos(a), cy + r * 0.80 * math.sin(a)
        s = r * 0.035
        d.polygon([(gx, gy - s), (gx + s * 0.6, gy), (gx, gy + s),
                   (gx - s * 0.6, gy)], fill=color + (alpha,))
    glow = layer.filter(ImageFilter.GaussianBlur(9))
    img = Image.alpha_composite(img.convert("RGBA"), glow)
    img = Image.alpha_composite(img, layer)
    return img.convert("RGB")


def chrome_poly(img, pts, palette=((235, 245, 255), (120, 200, 235),
                                    (70, 90, 180), (240, 170, 230)),
                outline=(255, 255, 255), outline_w=2):
    """Polygon filled with a horizontal chrome gradient."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1, y0, y1 = int(min(xs)), int(max(xs)), int(min(ys)), int(max(ys))
    w, h = max(x1 - x0, 1), max(y1 - y0, 1)
    grad = np.zeros((h, w, 3), dtype=np.float64)
    ts = np.linspace(0, 1, w)
    stops = [(i / (len(palette) - 1), c) for i, c in enumerate(palette)]
    for i in range(len(stops) - 1):
        p0, c0 = stops[i]
        p1, c1 = stops[i + 1]
        m = (ts >= p0) & (ts <= p1)
        t = np.clip((ts[m] - p0) / max(p1 - p0, 1e-9), 0, 1)
        for ch in range(3):
            grad[:, m, ch] = c0[ch] + (c1[ch] - c0[ch]) * t
    # diagonal sheen
    yy, xx = np.mgrid[0:h, 0:w]
    sheen = np.exp(-((xx / w + yy / h - 0.75) ** 2) / 0.02) * 70
    grad = np.clip(grad + sheen[:, :, None], 0, 255)
    patch = Image.fromarray(grad.astype(np.uint8), "RGB")
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon([(x - x0, y - y0) for x, y in pts], fill=255)
    img.paste(patch, (x0, y0), mask)
    if outline:
        ImageDraw.Draw(img, "RGBA").polygon(
            pts, outline=outline + (200,), width=outline_w)
    return img


def beam(img, x0, y0, x1, y1, width, color, alpha=110):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.line([x0, y0, x1, y1], fill=color + (alpha,), width=int(width))
    layer = layer.filter(ImageFilter.GaussianBlur(width * 0.45))
    img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    d = ImageDraw.Draw(img, "RGBA")
    d.line([x0, y0, x1, y1], fill=(255, 255, 255, 160),
           width=max(1, int(width * 0.18)))
    return img


def traveller(img, cx, ground_y, h, rim=(120, 230, 255), flip=1,
              orb=(255, 210, 120), staff=True, raise_arm=False):
    """The hooded traveller: dark cloak silhouette, neon rim light,
    glowing eyes inside the hood, staff topped with a star-orb.
    (cx, ground_y) = feet centre, h = total height in px."""
    s = h / 400.0  # design units

    def P(x, y):
        return (cx + flip * x * s, ground_y - y * s)

    # cloak outline (design space: feet y=0, head top y=400)
    cloak = [(-88, 0), (-72, 60), (-58, 150), (-52, 235), (-66, 300),
             (-40, 352), (-8, 388), (26, 392), (52, 356), (64, 300),
             (56, 225), (66, 140), (80, 55), (92, 0), (48, 14),
             (8, 4), (-40, 14)]
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    # rim-light silhouette, offset toward the light
    d.polygon([(x - flip * 5 * s, y - 3 * s) for x, y in map(lambda p: P(*p), cloak)],
              fill=rim + (255,))
    d.polygon([P(*p) for p in cloak], fill=(16, 14, 38, 255))
    # inner cloak shading + folds
    d.polygon([P(-52, 235), P(-30, 120), P(-6, 10), P(-40, 14), P(-72, 60)],
              fill=(30, 26, 66, 255))
    for fx in (-34, -8, 22, 44):
        d.line([P(fx, 210), P(fx + 8, 26)], fill=(52, 48, 110, 160),
               width=max(1, int(3 * s)))
    # sash + belt sigil
    d.polygon([P(-54, 238), P(58, 196), P(60, 172), P(-52, 214)],
              fill=(96, 40, 120, 255))
    bx, by = P(4, 205)
    d.ellipse([bx - 13 * s, by - 13 * s, bx + 13 * s, by + 13 * s],
              outline=(255, 215, 140, 255), width=max(1, int(3 * s)))
    d.polygon([(bx, by - 9 * s), (bx + 7 * s, by + 6 * s),
               (bx - 7 * s, by + 6 * s)], fill=(255, 215, 140, 255))
    # hood: outer shell, dark face void, two star eyes
    hx, hy = P(6, 348)
    d.ellipse([hx - 46 * s, hy - 52 * s, hx + 46 * s, hy + 46 * s],
              fill=(22, 18, 52, 255))
    d.arc([hx - 46 * s, hy - 52 * s, hx + 46 * s, hy + 46 * s],
          start=110, end=320, fill=rim + (255,), width=max(2, int(5 * s)))
    d.ellipse([hx - 30 * s, hy - 34 * s, hx + 30 * s, hy + 34 * s],
              fill=(5, 4, 16, 255))
    for ex in (-13, 13):
        exx, eyy = hx + flip * ex * s, hy - 2 * s
        d.ellipse([exx - 4.5 * s, eyy - 4.5 * s, exx + 4.5 * s, eyy + 4.5 * s],
                  fill=(170, 240, 255, 255))
    # scarf tails streaming behind
    d.polygon([P(-30, 312), P(-118, 268), P(-128, 238), P(-44, 282)],
              fill=(150, 52, 150, 235))
    d.polygon([P(-34, 296), P(-104, 232), P(-108, 208), P(-48, 268)],
              fill=(110, 36, 130, 235))
    # arm
    if raise_arm:
        d.line([P(40, 300), P(96, 372)], fill=(16, 14, 38, 255),
               width=max(2, int(26 * s)))
        d.line([P(40, 300), P(96, 372)], fill=rim + (200,),
               width=max(1, int(4 * s)))
    else:
        d.polygon([P(38, 302), P(74, 238), P(88, 196), P(62, 188),
                   P(48, 238)], fill=(16, 14, 38, 255))
    img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    if staff:
        sx = cx + flip * 96 * s
        top_y = ground_y - (428 if raise_arm else 408) * s
        d = ImageDraw.Draw(img, "RGBA")
        d.line([sx, ground_y - 6 * s, sx, top_y], fill=(70, 50, 90, 255),
               width=max(2, int(7 * s)))
        d.line([sx - 2 * s, ground_y, sx - 2 * s, top_y],
               fill=rim + (180,), width=max(1, int(2 * s)))
        # crescent cradle around the orb
        d.arc([sx - 30 * s, top_y - 34 * s, sx + 30 * s, top_y + 26 * s],
              start=300, end=200, fill=(255, 215, 140, 255),
              width=max(2, int(6 * s)))
        img = glow_dot(img, sx, top_y - 6 * s, 15 * s, orb)
    return img


def planet(img, cx, cy, r, bands, ring_color=(255, 210, 160), ring=True,
           tilt=0.30):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    if ring:  # back half of the ring
        for k in range(7):
            rr = r * (1.35 + 0.09 * k)
            a = int(150 - 16 * k)
            d.arc([cx - rr, cy - rr * tilt, cx + rr, cy + rr * tilt],
                  start=180, end=360, fill=ring_color + (a,),
                  width=max(2, int(r * 0.045)))
    img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    # banded sphere with limb shading
    yy, xx = np.mgrid[0:BH, 0:BW].astype(np.float64)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    inside = dist <= r
    t = np.clip((yy - (cy - r)) / (2 * r), 0, 1)
    arr = np.asarray(img).astype(np.float64)
    cols = np.zeros((BH, BW, 3))
    stops = [(i / (len(bands) - 1), c) for i, c in enumerate(bands)]
    for i in range(len(stops) - 1):
        p0, c0 = stops[i]
        p1, c1 = stops[i + 1]
        m = (t >= p0) & (t <= p1)
        tt = np.clip((t[m] - p0) / max(p1 - p0, 1e-9), 0, 1)
        for ch in range(3):
            cols[:, :, ch][m] = c0[ch] + (c1[ch] - c0[ch]) * tt
    shade = np.clip(1.28 - 0.62 * (dist / r) ** 2
                    + 0.30 * np.clip((cx - xx) / r, -1, 1), 0.42, 1.38)
    cols *= shade[:, :, None]
    arr[inside] = cols[inside]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([cx - r, cy - r, cx + r, cy + r],
              outline=(255, 240, 220, 90), width=2)
    if ring:  # front half of the ring
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for k in range(7):
            rr = r * (1.35 + 0.09 * k)
            a = int(190 - 18 * k)
            d.arc([cx - rr, cy - rr * tilt, cx + rr, cy + rr * tilt],
                  start=0, end=180, fill=ring_color + (a,),
                  width=max(2, int(r * 0.045)))
        img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    return img


def crystals(img, rng, base_y, n=9, palette=((140, 240, 255), (200, 150, 255),
                                              (255, 170, 220)),
             h_range=(90, 320), x_range=(0.02, 0.98)):
    for _ in range(n):
        x = rng.uniform(*x_range) * BW
        h = rng.uniform(*h_range)
        wdt = h * rng.uniform(0.16, 0.30)
        lean = rng.uniform(-0.14, 0.14) * h
        c = palette[rng.integers(len(palette))]
        tip = (x + lean, base_y - h)
        left, right = (x - wdt, base_y), (x + wdt, base_y)
        mid = (x + lean * 0.4, base_y - h * 0.42)
        img = chrome_poly(img, [left, tip, mid],
                          palette=(mix(c, (255, 255, 255), 0.55), c,
                                   mix(c, (20, 10, 60), 0.55)),
                          outline=mix(c, (255, 255, 255), 0.7), outline_w=1)
        img = chrome_poly(img, [mid, tip, right],
                          palette=(c, mix(c, (10, 8, 50), 0.45),
                                   mix(c, (60, 20, 90), 0.6)),
                          outline=mix(c, (255, 255, 255), 0.5), outline_w=1)
    return img


def horizon_grid(img, y0, color=(255, 80, 200), alpha=120):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for i in range(9):  # receding horizontal lines
        t = i / 8
        y = y0 + (BH - y0) * t * t
        d.line([0, y, BW, y], fill=color + (int(alpha * (0.35 + 0.65 * t)),),
               width=2)
    for i in range(-8, 9):  # perspective spokes
        d.line([BW / 2 + i * 26, y0, BW / 2 + i * 150, BH],
               fill=color + (int(alpha * 0.8),), width=2)
    glow = layer.filter(ImageFilter.GaussianBlur(5))
    img = Image.alpha_composite(img.convert("RGBA"), glow)
    img = Image.alpha_composite(img, layer)
    return img.convert("RGB")


def spaced_text(img, cx, y, text, fnt, color, spacing=10, glow_color=None):
    d = ImageDraw.Draw(img, "RGBA")
    widths = [d.textlength(ch, font=fnt) for ch in text]
    total = sum(widths) + spacing * (len(text) - 1)
    x = cx - total / 2
    if glow_color:
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        gd = ImageDraw.Draw(layer)
        gx = x
        for ch, wdt in zip(text, widths):
            gd.text((gx, y), ch, font=fnt, fill=glow_color + (255,))
            gx += wdt + spacing
        layer = layer.filter(ImageFilter.GaussianBlur(14))
        img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
        d = ImageDraw.Draw(img, "RGBA")
    for ch, wdt in zip(text, widths):
        d.text((x, y), ch, font=fnt, fill=color + (255,))
        x += wdt + spacing
    return img


def caption(img, text, sub=None):
    """Elegant lower-third chapter caption."""
    img = spaced_text(img, BW / 2, BH - 262, text, font(SANS_MED, 30),
                      (240, 235, 255), spacing=7, glow_color=(120, 80, 220))
    if sub:
        img = spaced_text(img, BW / 2, BH - 214, sub, font(SANS, 23),
                          (190, 200, 235), spacing=5)
    d = ImageDraw.Draw(img, "RGBA")
    d.line([BW / 2 - 90, BH - 280, BW / 2 + 90, BH - 280],
           fill=(255, 215, 140, 200), width=2)
    return img


def finish(img, rng, grain=5.0):
    """Vignette + a whisper of film grain."""
    yy, xx = np.mgrid[0:BH, 0:BW].astype(np.float64)
    dist = np.sqrt(((xx - BW / 2) / (BW * 0.72)) ** 2
                   + ((yy - BH / 2) / (BH * 0.62)) ** 2)
    vig = np.clip(1.06 - 0.42 * dist ** 2, 0.55, 1.06)
    arr = np.asarray(img).astype(np.float64) * vig[:, :, None]
    arr += rng.normal(0, grain, (BH, BW, 1))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


# ---------------------------------------------------------------- scenes
def scene1(rng):
    """Title shot: traveller before a giant ringed planet."""
    img = vgrad(BW, BH, [(0, (10, 6, 44)), (0.45, (52, 18, 104)),
                         (0.75, (128, 36, 128)), (1, (24, 8, 52))])
    img = nebula(img, rng, [(150, 60, 220), (255, 90, 180), (60, 140, 255)],
                 n=30, alpha=105)
    img = stars(img, rng, 520)
    img = planet(img, BW * 0.52, BH * 0.34, 265,
                 bands=[(255, 205, 150), (240, 130, 170), (150, 90, 210),
                        (80, 60, 170), (200, 110, 190), (255, 190, 140)],
                 ring_color=(255, 220, 175))
    img = sigil(img, BW * 0.52, BH * 0.34, 330, (255, 215, 150), rng,
                width=2, alpha=120, spokes=12)
    # chrome horizon + traveller on a crystal shore
    img = horizon_grid(img, BH * 0.80, color=(255, 90, 210), alpha=95)
    img = crystals(img, rng, BH * 0.985, n=7, h_range=(60, 190))
    img = traveller(img, BW * 0.40, BH * 0.905, 430, rim=(140, 235, 255))
    img = glow_dot(img, BW * 0.82, BH * 0.16, 10, (160, 240, 255))
    img = spaced_text(img, BW / 2, 88, "ASTRAL AGE", font(SERIF, 84),
                      (255, 244, 220), spacing=12, glow_color=(255, 140, 220))
    img = spaced_text(img, BW / 2, 208, "ONE MINUTE OF STAR MAGIC",
                      font(SANS_MED, 27), (215, 225, 255), spacing=8,
                      glow_color=(90, 120, 255))
    return finish(img, rng)


def scene2(rng):
    """Chrome pyramid temple under a teal nebula, twin moons."""
    img = vgrad(BW, BH, [(0, (4, 22, 48)), (0.5, (10, 70, 96)),
                         (0.8, (24, 120, 120)), (1, (6, 26, 44))])
    img = nebula(img, rng, [(40, 220, 200), (60, 140, 255), (140, 255, 210)],
                 n=26, alpha=95)
    img = stars(img, rng, 460)
    img = planet(img, BW * 0.20, BH * 0.17, 74,
                 bands=[(220, 255, 245), (140, 230, 220), (70, 170, 200),
                        (200, 250, 240)], ring=False)
    img = planet(img, BW * 0.84, BH * 0.26, 44,
                 bands=[(255, 235, 210), (240, 190, 160), (190, 140, 190)],
                 ring=False)
    apex = (BW * 0.50, BH * 0.30)
    base_y = BH * 0.82
    img = beam(img, apex[0], apex[1] - 6, apex[0], BH * 0.06, 16,
               (140, 255, 230), alpha=130)
    img = glow_dot(img, apex[0], apex[1], 20, (170, 255, 235))
    img = chrome_poly(img, [(BW * 0.08, base_y), apex, (BW * 0.50, base_y)],
                      palette=((240, 255, 255), (150, 230, 235),
                               (60, 130, 190), (200, 250, 240)))
    img = chrome_poly(img, [apex, (BW * 0.92, base_y), (BW * 0.50, base_y)],
                      palette=((150, 220, 240), (70, 120, 200),
                               (36, 60, 140), (150, 120, 220)))
    # temple steps + glowing doorway sigil
    d = ImageDraw.Draw(img, "RGBA")
    for i in range(5):
        y = base_y + i * 34
        wdt = 300 + i * 74
        d.rectangle([BW / 2 - wdt / 2, y, BW / 2 + wdt / 2, y + 22],
                    fill=(18, 40, 74, 255), outline=(120, 240, 230, 160),
                    width=2)
    door_y = BH * 0.665
    d.polygon([(BW / 2 - 52, base_y), (BW / 2, door_y), (BW / 2 + 52, base_y)],
              fill=(8, 10, 40, 255), outline=(160, 255, 240, 255), width=3)
    img = sigil(img, BW / 2, BH * 0.735, 62, (150, 255, 235), rng, width=2)
    img = crystals(img, rng, BH * 0.99, n=8, h_range=(70, 230),
                   palette=((140, 255, 230), (120, 210, 255), (190, 255, 200)))
    img = traveller(img, BW * 0.50, BH * 0.975, 330, rim=(150, 255, 235))
    img = caption(img, "I · THE CHROME TEMPLE", "the gate remembers her name")
    return finish(img, rng)


def scene3(rng):
    """The sigil gate opens: a huge rotating-feel magic circle portal."""
    img = vgrad(BW, BH, [(0, (16, 4, 44)), (0.55, (66, 16, 110)),
                         (1, (12, 6, 40))])
    img = nebula(img, rng, [(200, 70, 255), (255, 90, 200), (90, 80, 255)],
                 n=30, alpha=110)
    img = stars(img, rng, 500)
    cx, cy = BW * 0.50, BH * 0.40
    # portal interior: swirling nebula disc
    disc = Image.new("RGBA", (BW, BH), (0, 0, 0, 0))
    dd = ImageDraw.Draw(disc)
    for r in range(300, 0, -6):
        t = r / 300
        c = mix((255, 190, 240), (60, 30, 160), t)
        dd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c + (255,))
    disc = disc.filter(ImageFilter.GaussianBlur(6))
    mask = Image.new("L", (BW, BH), 0)
    ImageDraw.Draw(mask).ellipse([cx - 298, cy - 298, cx + 298, cy + 298],
                                 fill=255)
    img.paste(disc.convert("RGB"), (0, 0), mask)
    img = stars(img, rng, 160, bright=255)
    # spiral arms inside the portal
    d = ImageDraw.Draw(img, "RGBA")
    for arm in range(3):
        pts = []
        for i in range(90):
            t = i / 89
            a = arm * 2.1 + t * 4.6
            r = 24 + t * 262
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        d.line(pts, fill=(255, 225, 250, 150), width=5)
        d.line(pts, fill=(255, 255, 255, 190), width=2)
    img = sigil(img, cx, cy, 345, (255, 190, 240), rng, width=4, spokes=16)
    img = sigil(img, cx, cy, 262, (150, 235, 255), rng, width=2, alpha=170,
                spokes=8)
    img = glow_dot(img, cx, cy, 26, (255, 210, 250))
    # floating chrome shards orbiting the gate
    for i in range(7):
        a = i * 0.9 + 0.4
        sx, sy = cx + 405 * math.cos(a), cy + 405 * math.sin(a)
        s = rng.uniform(26, 54)
        img = chrome_poly(img, [(sx, sy - s), (sx + s * 0.42, sy + s * 0.6),
                                (sx - s * 0.42, sy + s * 0.6)],
                          palette=((255, 240, 255), (230, 160, 255),
                                   (120, 80, 220)))
    img = horizon_grid(img, BH * 0.86, color=(200, 110, 255), alpha=80)
    img = traveller(img, BW * 0.34, BH * 0.945, 360, rim=(255, 170, 240),
                    orb=(255, 170, 240))
    img = beam(img, BW * 0.34 + 86, BH * 0.945 - 372, cx - 60, cy + 190, 10,
               (255, 170, 240), alpha=90)
    img = caption(img, "II · THE SIGIL GATE", "she knocks three times on the sky")
    return finish(img, rng)


def scene4(rng):
    """Crossing a crystal bridge over a sea of clouds at violet dusk."""
    img = vgrad(BW, BH, [(0, (26, 10, 70)), (0.42, (110, 40, 140)),
                         (0.66, (240, 110, 150)), (1, (40, 16, 80))])
    img = nebula(img, rng, [(255, 140, 190), (170, 90, 255), (255, 190, 130)],
                 n=24, alpha=95, y_range=(0.0, 0.55))
    img = stars(img, rng, 380, y_max=0.55)
    img = planet(img, BW * 0.78, BH * 0.20, 120,
                 bands=[(255, 220, 190), (250, 160, 180), (190, 110, 210),
                        (120, 80, 190)], ring_color=(255, 215, 190))
    # cloud sea
    layer = Image.new("RGB", (BW, BH), (0, 0, 0))
    d = ImageDraw.Draw(layer)
    for _ in range(70):
        cx = rng.uniform(-80, BW + 80)
        cy = rng.uniform(BH * 0.60, BH * 1.02)
        rx, ry = rng.uniform(90, 260), rng.uniform(26, 62)
        c = [(255, 180, 210), (200, 150, 255),
             (255, 215, 190)][rng.integers(3)]
        d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry],
                  fill=tuple(int(v * 0.42) for v in c))
    layer = layer.filter(ImageFilter.GaussianBlur(34))
    img = screen(img, layer)
    # crystal bridge arc
    d = ImageDraw.Draw(img, "RGBA")
    pts_top, pts_bot = [], []
    for i in range(61):
        t = i / 60
        x = lerp(-30, BW + 30, t)
        y = BH * 0.70 - math.sin(t * math.pi) * BH * 0.085
        pts_top.append((x, y))
        pts_bot.append((x, y + 30 + 26 * math.sin(t * math.pi)))
    d.polygon(pts_top + pts_bot[::-1], fill=(34, 26, 84, 255))
    d.line(pts_top, fill=(170, 240, 255, 255), width=5)
    for i in range(0, 61, 4):  # bridge balusters of light
        x, y = pts_top[i]
        d.line([x, y, x, y - 44], fill=(255, 215, 160, 200), width=3)
        d.ellipse([x - 5, y - 54, x + 5, y - 44], fill=(255, 230, 180, 255))
    # crystal shards hanging beneath the bridge, over the cloud sea
    for i in range(9):
        t = 0.08 + i * 0.105
        x = lerp(0, BW, t)
        y = BH * 0.70 - math.sin(t * math.pi) * BH * 0.085 + 52
        ln = rng.uniform(70, 190)
        wdt = rng.uniform(14, 30)
        img = chrome_poly(img, [(x - wdt, y), (x + wdt, y), (x, y + ln)],
                          palette=((255, 230, 250), (220, 160, 240),
                                   (130, 90, 210)),
                          outline=(255, 240, 255), outline_w=1)
        img = glow_dot(img, x, y + ln, 5, (255, 215, 170), strength=0.8)
    img = sigil(img, BW * 0.50, BH * 0.845, 92, (255, 220, 190), rng,
                width=2, alpha=150, spokes=8)
    img = crystals(img, rng, BH * 0.78, n=5, h_range=(120, 300),
                   x_range=(0.0, 0.16))
    img = crystals(img, rng, BH * 0.80, n=5, h_range=(120, 320),
                   x_range=(0.84, 1.0))
    bridge_y = BH * 0.70 - BH * 0.085
    img = traveller(img, BW * 0.46, bridge_y + 4, 380, rim=(255, 190, 170))
    img = caption(img, "III · THE CRYSTAL BRIDGE", "every step rings like a bell")
    return finish(img, rng)


def scene5(rng):
    """A nebula whale made of stars swims across the deep sky."""
    img = vgrad(BW, BH, [(0, (4, 10, 52)), (0.55, (16, 40, 110)),
                         (1, (30, 12, 76))])
    img = nebula(img, rng, [(70, 160, 255), (150, 90, 255), (60, 230, 220)],
                 n=30, alpha=105)
    img = stars(img, rng, 640)
    # whale body: smooth bezier-ish silhouette, filled with nebula + stars
    cx, cy, L = BW * 0.54, BH * 0.38, 530
    top, bot = [], []
    for i in range(81):
        t = i / 80
        x = cx - L / 2 + t * L
        bulge = math.sin((0.12 + 0.80 * t) * math.pi) ** 0.75
        head = 1.0 - 0.35 * max(0.0, t - 0.82) / 0.18
        top.append((x, cy - 122 * bulge * head - 20 * math.sin(t * 5.2)))
        bot.append((x, cy + 104 * bulge * head))
    body = top + bot[::-1]
    mask = Image.new("L", (BW, BH), 0)
    ImageDraw.Draw(mask).polygon(body, fill=255)
    fill = vgrad(BW, BH, [(0, (90, 200, 255)), (0.4, (110, 110, 255)),
                          (0.75, (220, 110, 255)), (1, (255, 170, 220))])
    fill = nebula(fill, rng, [(255, 255, 255), (160, 240, 255),
                              (255, 190, 240)], n=16, alpha=120)
    fill = stars(fill, rng, 700)
    img.paste(fill, (0, 0), mask)
    d = ImageDraw.Draw(img, "RGBA")
    d.polygon(body, outline=(200, 240, 255, 230), width=3)
    # tail flukes + pectoral fin
    tx, ty = cx - L / 2, cy - 10
    for sgn in (-1, 1):
        fluke = [(tx + 26, ty), (tx - 120, ty + sgn * 128),
                 (tx - 138, ty + sgn * 44), (tx - 40, ty + sgn * 26)]
        img = chrome_poly(img, fluke,
                          palette=((210, 245, 255), (130, 180, 255),
                                   (150, 110, 240), (255, 190, 235)))
    fin = [(cx + 60, cy + 78), (cx - 30, cy + 238), (cx + 128, cy + 128)]
    img = chrome_poly(img, fin, palette=((220, 250, 255), (150, 200, 255),
                                         (170, 130, 250)))
    d = ImageDraw.Draw(img, "RGBA")
    ex, ey = cx + L * 0.36, cy - 26  # kind star eye + smile
    img = glow_dot(img, ex, ey, 11, (190, 245, 255))
    d = ImageDraw.Draw(img, "RGBA")
    d.arc([ex - 66, ey - 6, ex + 66, ey + 84], start=15, end=105,
          fill=(230, 250, 255, 220), width=4)
    for i in range(6):  # constellation runes along the back
        t = 0.16 + i * 0.13
        x = cx - L / 2 + t * L
        y = cy - 122 * (math.sin((0.12 + 0.80 * t) * math.pi) ** 0.75) + 36
        img = sigil(img, x, y, 21, (255, 235, 190), rng, width=1, alpha=200,
                    spokes=6)
    # cliff + tiny traveller waving up at the whale
    d = ImageDraw.Draw(img, "RGBA")
    d.polygon([(0, BH), (0, BH * 0.86), (BW * 0.30, BH * 0.80),
               (BW * 0.44, BH * 0.90), (BW * 0.52, BH)], fill=(14, 12, 44, 255))
    d.line([(0, BH * 0.86), (BW * 0.30, BH * 0.80), (BW * 0.44, BH * 0.90)],
           fill=(140, 230, 255, 255), width=4)
    img = crystals(img, rng, BH * 0.99, n=6, h_range=(60, 190),
                   x_range=(0.55, 1.0))
    img = traveller(img, BW * 0.27, BH * 0.815, 300, rim=(150, 235, 255),
                    raise_arm=True)
    img = caption(img, "IV · THE STAR WHALE", "it sings in a key older than maps")
    return finish(img, rng)


def scene6(rng):
    """Floating chrome orrery: rings, planets, a golden sun-core."""
    img = vgrad(BW, BH, [(0, (20, 8, 58)), (0.5, (64, 26, 110)),
                         (1, (16, 8, 48))])
    img = nebula(img, rng, [(255, 170, 90), (200, 90, 255), (90, 160, 255)],
                 n=26, alpha=100)
    img = stars(img, rng, 520)
    cx, cy = BW * 0.50, BH * 0.42
    img = glow_dot(img, cx, cy, 58, (255, 200, 110), strength=1.15)
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([cx - 44, cy - 44, cx + 44, cy + 44], fill=(255, 226, 160, 255))
    d.ellipse([cx - 44, cy - 44, cx + 44, cy + 44],
              outline=(255, 255, 240, 255), width=3)
    ring_specs = [(150, (255, 215, 150)), (225, (150, 235, 255)),
                  (305, (255, 170, 230)), (385, (190, 170, 255))]
    planet_specs = [(150, 0.7, 30, [(255, 210, 170), (240, 150, 150),
                                    (180, 100, 190)]),
                    (225, 2.6, 42, [(190, 250, 240), (110, 220, 220),
                                    (70, 150, 210)]),
                    (305, 5.1, 54, [(255, 200, 230), (230, 130, 220),
                                    (140, 90, 220)]),
                    (385, 3.9, 36, [(220, 235, 255), (160, 190, 255),
                                    (110, 120, 230)])]
    for r, col in ring_specs:
        for tilt, a in [(0.34, 215), (0.34, 70)]:
            pass
        d.ellipse([cx - r, cy - r * 0.34, cx + r, cy + r * 0.34],
                  outline=col + (215,), width=4)
        d.ellipse([cx - r, cy - r, cx + r, cy + r],
                  outline=col + (52,), width=2)
    img = sigil(img, cx, cy, 425, (255, 220, 170), rng, width=2, alpha=105,
                spokes=12)
    for r, ang, pr, bands in planet_specs:
        px = cx + r * math.cos(ang)
        py = cy + r * 0.34 * math.sin(ang)
        img = planet(img, px, py, pr, bands=bands, ring=(pr > 48),
                     ring_color=(255, 230, 200))
    # chrome armillary arcs crossing the core
    for ang in (0.5, 1.35, 2.2):
        layer = Image.new("RGBA", (BW, BH), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        ld.ellipse([cx - 262, cy - 96, cx + 262, cy + 96],
                   outline=(240, 250, 255, 190), width=6)
        layer = layer.rotate(math.degrees(ang), resample=Image.BILINEAR,
                             center=(cx, cy))
        layer = layer.resize((BW, BH))
        img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    img = horizon_grid(img, BH * 0.88, color=(255, 180, 110), alpha=75)
    img = traveller(img, BW * 0.50, BH * 0.955, 300, rim=(255, 215, 150),
                    orb=(255, 215, 150))
    img = caption(img, "V · THE ORRERY OF DAWN", "she winds the sky by hand")
    return finish(img, rng)


def scene7(rng):
    """The traveller casts: a spiral of star magic from her staff."""
    img = vgrad(BW, BH, [(0, (8, 16, 64)), (0.5, (40, 30, 120)),
                         (1, (14, 10, 54))])
    img = nebula(img, rng, [(90, 220, 255), (170, 110, 255), (255, 150, 220)],
                 n=28, alpha=105)
    img = stars(img, rng, 560)
    img = planet(img, BW * 0.16, BH * 0.15, 66,
                 bands=[(230, 250, 255), (160, 220, 250), (110, 150, 230)],
                 ring=False)
    # great spiral galaxy of light, upper right
    gx, gy = BW * 0.62, BH * 0.30
    d = ImageDraw.Draw(img, "RGBA")
    for arm in range(3):
        for i in range(130):
            t = i / 129
            a = arm * 2.09 + t * 5.4
            r = 16 + t * 300
            x = gx + r * math.cos(a) * 1.0
            y = gy + r * math.sin(a) * 0.82
            s = 3.0 + 7.5 * (1 - t)
            col = mix((255, 240, 200), (140, 200, 255), t)
            d.ellipse([x - s, y - s, x + s, y + s], fill=col + (int(235 - 120 * t),))
    img = glow_dot(img, gx, gy, 34, (255, 235, 190), strength=1.1)
    img = sigil(img, gx, gy, 330, (170, 235, 255), rng, width=2, alpha=130,
                spokes=12)
    # rocky perch + traveller casting upward
    d = ImageDraw.Draw(img, "RGBA")
    d.polygon([(0, BH), (0, BH * 0.90), (BW * 0.34, BH * 0.845),
               (BW * 0.58, BH * 0.92), (BW * 0.66, BH)], fill=(16, 14, 48, 255))
    d.line([(0, BH * 0.90), (BW * 0.34, BH * 0.845), (BW * 0.58, BH * 0.92)],
           fill=(150, 235, 255, 255), width=4)
    img = crystals(img, rng, BH * 0.99, n=7, h_range=(70, 240),
                   x_range=(0.62, 1.0))
    tx, ty = BW * 0.30, BH * 0.862
    img = traveller(img, tx, ty, 430, rim=(150, 240, 255), raise_arm=True)
    orb_x, orb_y = tx + 103, ty - 460
    # ribbons of magic from orb to galaxy
    for k, col in enumerate([(255, 215, 140), (150, 240, 255),
                             (255, 170, 235)]):
        pts = []
        for i in range(61):
            t = i / 60
            x = lerp(orb_x, gx, t) + math.sin(t * 9 + k * 2.1) * 44 * (1 - t)
            y = lerp(orb_y, gy, t) + math.cos(t * 7 + k * 2.1) * 36 * (1 - t)
            pts.append((x, y))
        layer = Image.new("RGBA", (BW, BH), (0, 0, 0, 0))
        ImageDraw.Draw(layer).line(pts, fill=col + (170,), width=7)
        layer = layer.filter(ImageFilter.GaussianBlur(7))
        img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
        ImageDraw.Draw(img, "RGBA").line(pts, fill=(255, 255, 255, 200),
                                         width=2)
    for _ in range(46):  # rising sparks around her
        x = tx + rng.normal(0, 150)
        y = ty - rng.uniform(0, 560)
        img = glow_dot(img, x, y, rng.uniform(2.5, 6),
                       [(255, 220, 150), (160, 240, 255),
                        (255, 190, 240)][rng.integers(3)], strength=0.8)
    img = caption(img, "VI · STAR MAGIC", "the spell is only a remembered song")
    return finish(img, rng)


def scene8(rng):
    """Dawn return: the traveller, the planet, the title once more."""
    img = vgrad(BW, BH, [(0, (30, 16, 84)), (0.38, (140, 60, 150)),
                         (0.62, (255, 150, 130)), (0.80, (255, 205, 140)),
                         (1, (52, 24, 84))])
    img = nebula(img, rng, [(255, 170, 140), (255, 120, 190), (170, 110, 255)],
                 n=22, alpha=90, y_range=(0.0, 0.6))
    img = stars(img, rng, 300, y_max=0.5)
    # rising sun disc with 80s scanline cuts
    sx, sy, sr = BW * 0.50, BH * 0.52, 235
    layer = Image.new("RGBA", (BW, BH), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    for i in range(48):
        t = i / 47
        y = sy - sr + 2 * sr * t
        half = math.sqrt(max(sr * sr - (y - sy) ** 2, 0))
        if t > 0.55 and (i % 3 == 2):
            continue  # retro banding near the bottom of the sun
        col = mix((255, 226, 150), (255, 84, 160), t)
        ld.line([sx - half, y, sx + half, y], fill=col + (255,),
                width=int(2 * sr / 48) + 1)
    img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    img = glow_dot(img, sx, sy, 60, (255, 210, 150), strength=0.85)
    img = planet(img, BW * 0.82, BH * 0.17, 82,
                 bands=[(255, 225, 195), (245, 165, 185), (175, 115, 215)],
                 ring_color=(255, 225, 195))
    img = sigil(img, sx, sy, 300, (255, 235, 200), rng, width=2, alpha=130,
                spokes=12)
    img = horizon_grid(img, BH * 0.78, color=(255, 120, 190), alpha=110)
    img = crystals(img, rng, BH * 0.99, n=8, h_range=(70, 260),
                   palette=((255, 210, 170), (255, 170, 220), (190, 200, 255)))
    img = traveller(img, BW * 0.42, BH * 0.925, 460, rim=(255, 220, 170),
                    orb=(255, 220, 170))
    img = spaced_text(img, BW / 2, 92, "ASTRAL AGE", font(SERIF, 84),
                      (255, 246, 226), spacing=12, glow_color=(255, 130, 190))
    img = spaced_text(img, BW / 2, 206, "THE JOURNEY BEGINS",
                      font(SANS_MED, 28), (255, 240, 230), spacing=9,
                      glow_color=(200, 90, 160))
    img = caption(img, "TO BE CONTINUED", "episode one · the hooded traveller")
    return finish(img, rng)


SCENES = [scene1, scene2, scene3, scene4, scene5, scene6, scene7, scene8]
# camera: (start centre, end centre, start crop w, end crop w) in canvas px
CAMERA = [
    ((0.50, 0.50), (0.50, 0.47), 880, 800),
    ((0.50, 0.48), (0.50, 0.44), 850, 790),
    ((0.50, 0.47), (0.50, 0.50), 860, 800),
    ((0.46, 0.50), (0.54, 0.50), 850, 800),
    ((0.46, 0.48), (0.54, 0.47), 860, 800),
    ((0.50, 0.50), (0.50, 0.46), 870, 800),
    ((0.48, 0.50), (0.52, 0.46), 860, 800),
    ((0.50, 0.50), (0.50, 0.47), 880, 810),
]


# ---------------------------------------------------------------- audio
def make_audio(path, duration=DURATION, sr=44100):
    """Original synth score: detuned pad chords, slow arpeggio, soft
    bass, echo reverb. Progression Am9 - Fmaj7 - Cmaj9 - G6 (x2)."""
    rng = np.random.default_rng(SEED + 7)
    n = int(duration * sr)
    t = np.arange(n) / sr
    out = np.zeros((n, 2))

    def freq(midi):
        return 440.0 * 2 ** ((midi - 69) / 12)

    chords = [[57, 60, 64, 71], [53, 57, 60, 64],
              [48, 55, 59, 62], [55, 59, 62, 64]]
    chord_len = duration / (len(chords) * 2)

    def pad(midi, start, length, gain, pan):
        i0, i1 = int(start * sr), min(n, int((start + length) * sr))
        if i1 <= i0:
            return
        tt = np.arange(i1 - i0) / sr
        env = np.minimum(tt / 1.6, 1.0) * np.minimum((length - tt) / 1.8, 1.0)
        env = np.clip(env, 0, 1) ** 1.4
        sig = np.zeros(i1 - i0)
        # slow filter sweep approximated in 0.5 s blocks, each block a
        # one-pole lowpass (scipy lfilter if present, else cumulative
        # mean smoothing, which sounds near-identical for a pad)
        try:
            from scipy.signal import lfilter
        except Exception:
            lfilter = None
        for det in (-6, 0, 6):  # detuned saws, softened
            f = freq(midi) * 2 ** (det / 1200)
            phase = (f * tt) % 1.0
            saw = 2 * phase - 1
            if lfilter is not None:
                y = np.zeros_like(saw)
                block = sr // 2
                zi = np.zeros(1)
                for b0 in range(0, len(saw), block):
                    a = 0.05 + 0.035 * (0.5 + 0.5 * math.sin(
                        2 * math.pi * 0.07 * (b0 / sr) + midi))
                    seg, zi = lfilter([a], [1, -(1 - a)],
                                      saw[b0:b0 + block], zi=zi)
                    y[b0:b0 + block] = seg
            else:
                k = 24
                y = np.convolve(saw, np.ones(k) / k, mode="same")
            sig += y
        sig *= env * gain
        out[i0:i1, 0] += sig * (1 - pan)
        out[i0:i1, 1] += sig * pan

    for rep in range(2):
        for ci, chord in enumerate(chords):
            start = (rep * len(chords) + ci) * chord_len
            for k, midi in enumerate(chord):
                pad(midi + 12, start, chord_len + 1.2, 0.055,
                    0.3 + 0.13 * k)
            pad(chord[0] - 12, start, chord_len + 0.6, 0.16, 0.5)  # bass
            # slow bell arpeggio, one note every 0.75 s
            steps = int(chord_len / 0.75)
            for s_i in range(steps):
                midi = chord[s_i % len(chord)] + 24
                st = start + s_i * 0.75
                i0 = int(st * sr)
                ln = min(int(1.6 * sr), n - i0)
                if ln <= 0:
                    continue
                tt = np.arange(ln) / sr
                env = np.exp(-tt * 2.6) * np.minimum(tt / 0.01, 1)
                sig = (np.sin(2 * np.pi * freq(midi) * tt)
                       + 0.35 * np.sin(2 * np.pi * freq(midi) * 2 * tt)
                       + 0.12 * np.sin(2 * np.pi * freq(midi) * 3.01 * tt))
                pan = 0.25 + 0.5 * ((s_i * 0.37) % 1.0)
                out[i0:i0 + ln, 0] += sig * env * 0.11 * (1 - pan)
                out[i0:i0 + ln, 1] += sig * env * 0.11 * pan
    # gentle master fade in/out
    fade = int(1.2 * sr)
    out[:fade] *= np.linspace(0, 1, fade)[:, None]
    out[-fade:] *= np.linspace(1, 0, fade)[:, None]
    # echo reverb: a few decaying, alternating-pan taps
    wet = np.zeros_like(out)
    for delay_s, g in [(0.31, 0.32), (0.53, 0.22), (0.79, 0.14), (1.13, 0.08)]:
        dly = int(delay_s * sr)
        wet[dly:, 0] += out[:-dly, 1] * g
        wet[dly:, 1] += out[:-dly, 0] * g
    out = out + wet
    out /= max(np.abs(out).max(), 1e-9)
    out *= 0.82
    pcm = (out * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


# ---------------------------------------------------------------- render
def render_frames(scenes):
    """Yield 720x1280 RGB frames: slow camera crop + drifting star
    particles + 0.8 s crossfades between scenes."""
    rng = np.random.default_rng(SEED + 99)
    n_particles = 130
    px = rng.uniform(0, W, n_particles)
    py = rng.uniform(0, H, n_particles)
    pv = rng.uniform(6, 26, n_particles)          # px per second, upward
    pr = rng.uniform(0.8, 2.6, n_particles)
    pcol = [tuple(int(v) for v in c) for c in
            rng.choice([(255, 240, 210), (170, 235, 255), (255, 190, 240)],
                       size=n_particles)]
    total = int(DURATION * FPS)
    fade = int(0.8 * FPS)
    scene_frames = int(SCENE_S * FPS)

    def scene_frame(idx, local_t):
        (c0, c1, w0, w1) = CAMERA[idx]
        e = local_t * local_t * (3 - 2 * local_t)  # smoothstep
        cw = lerp(w0, w1, e)
        ch = cw * H / W
        cx = lerp(c0[0], c1[0], e) * BW
        cy = lerp(c0[1], c1[1], e) * BH
        x0 = int(np.clip(cx - cw / 2, 0, BW - cw))
        y0 = int(np.clip(cy - ch / 2, 0, BH - ch))
        crop = scenes[idx].crop((x0, y0, x0 + int(cw), y0 + int(ch)))
        return crop.resize((W, H), Image.BILINEAR)

    for f in range(total):
        idx = min(f // scene_frames, N_SCENES - 1)
        local = (f - idx * scene_frames) / scene_frames
        frame = scene_frame(idx, local)
        # crossfade into the next scene near the boundary
        into = f - idx * scene_frames
        if idx < N_SCENES - 1 and into >= scene_frames - fade:
            nxt = scene_frame(idx + 1, 0.0)
            a = (into - (scene_frames - fade) + 1) / (fade + 1)
            frame = Image.blend(frame, nxt, float(a))
        # drifting magic particles
        tt = f / FPS
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for i in range(n_particles):
            y = (py[i] - pv[i] * tt) % H
            x = px[i] + 14 * math.sin(tt * 0.5 + i)
            tw = 0.45 + 0.55 * abs(math.sin(tt * 1.7 + i * 1.3))
            r = pr[i]
            d.ellipse([x - r, y - r, x + r, y + r],
                      fill=pcol[i] + (int(190 * tw),))
        frame = Image.alpha_composite(frame.convert("RGBA"), layer)
        yield frame.convert("RGB")


def main():
    rng = np.random.default_rng(SEED)
    print("painting scenes...")
    scenes = [fn(np.random.default_rng(SEED + 100 + i))
              for i, fn in enumerate(SCENES)]
    wav = os.path.join(HERE, "_score.wav")
    print("synthesising score...")
    make_audio(wav)
    out = os.path.join(HERE, "video.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", wav,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19",
           "-preset", "medium", "-profile:v", "high",
           "-c:a", "aac", "-b:a", "160k",
           "-t", str(DURATION), "-movflags", "+faststart", out]
    print("encoding video.mp4 ...")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for frame in render_frames(scenes):
        proc.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
    proc.stdin.close()
    proc.wait()
    os.remove(wav)
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed: {proc.returncode}")
    print(out)


if __name__ == "__main__":
    main()
