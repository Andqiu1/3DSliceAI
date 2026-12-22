"""Pictures for the "Real or game?" page: pieces of real photographs and pieces of pictures from the village game, at one size.

    python scripts/make_real_or_game.py --game <folder with pictures of -VillageTour -VillageFaces -VillagePlain>

The photographs are scans of real walls and roofs (Poly Haven, CC0), taken in flat light, each with its measured height.  A wall in
the game stands in the sun, so the scans get a sun from the side as well, worked out from that height: otherwise the light alone
would tell the two apart.  Both kinds are cut to the same size in centimetres and saved the same way.
Writes pages/assets/real/*.jpg and pairs.json.
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "pages", "assets", "real")
SIZE, WIDE = 480, 125.0                                                          # pixels and centimetres of a picture
# material -> scans (file, its width in cm, depth of its relief in cm), views of the game (name, centres of the pieces in shares of the picture)
POLY, VILLAGE = "assets/polyhaven/", "unreal/Village/Photos/"
PAIRS = {
    "brick": ([(VILLAGE + "mossy_brick", 145, 1.5), (POLY + "random_bricks_thick", 200, 2.0)], [("red_brick_front", [(0.5, 0.5)]), ("old_brick_front", [(0.5, 0.5)])]),
    "old stone wall": ([(VILLAGE + "mossy_stone_wall", 200, 3.5)], [("grey_stone_front", [(0.5, 0.5)]), ("field_stone_front", [(0.5, 0.5)])]),
    "cut stone": ([(VILLAGE + "mossy_sandstone", 190, 2.0)], [("cut_stone_front", [(0.55, 0.5), (0.81, 0.5)])]),
    "roof tiles": ([(POLY + "clay_roof_tiles_02", 200, 5.0)], [("clay_tiles_front", [(0.35, 0.5), (0.65, 0.5)])]),
    "slate roof": ([(VILLAGE + "grey_roof_tiles_02", 150, 1.2)], [("slate_front", [(0.35, 0.5), (0.65, 0.5)])]),
}
VIEW, FAR = 82.0, 210.0                                                          # degrees across and centimetres to the wall, in -VillageFaces

def linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def load(name):
    for end in (".png", ".jpg"):
        if os.path.exists(os.path.join(ROOT, name + "_diff" + end)):
            colour = linear(np.asarray(Image.open(os.path.join(ROOT, name + "_diff" + end)).convert("RGB")).astype("float32") / 255)
    h = np.asarray(Image.open(os.path.join(ROOT, name + "_disp.png"))).astype("float32")
    h = h if h.ndim == 2 else h[..., 0]
    low, high = np.percentile(h, [0.5, 99.5])
    return colour, np.clip((h - low) / (high - low), 0, 1)


def blur(a, r):
    for axis in (0, 1):
        a = sum(np.roll(a, k, axis) for k in range(-r, r + 1)) / (2 * r + 1)
    return a


def in_the_sun(colour, h, wide, deep, side):
    """The scan as it looks when the sun stands beside and above it: light by the slope, shadows of what stands out, darker joints."""
    n = h.shape[0]
    cm = wide / n
    z = h * deep
    gx, gy = (np.roll(z, -1, 1) - np.roll(z, 1, 1)) / (2 * cm), (np.roll(z, -1, 0) - np.roll(z, 1, 0)) / (2 * cm)
    up = 1 / np.sqrt(gx ** 2 + gy ** 2 + 1)
    sun = np.array([0.62 * side, -0.52, 0.60]); sun /= np.linalg.norm(sun)       # x to the right, y down, z out of the wall
    lit = np.clip((-gx * sun[0] - gy * sun[1] + sun[2]) * up, 0, 1)
    shade = np.zeros_like(z)
    for k in range(1, 15):                                                       # what stands between a place and the sun
        d = k * 0.35
        dx, dy = int(round(d * sun[0] / sun[2] / cm)), int(round(d * sun[1] / sun[2] / cm))
        shade = np.maximum(shade, np.roll(z, (-dy, -dx), (0, 1)) - z - d)
    lit = lit * (1 - np.clip(shade / 0.25, 0, 1))
    sky = np.clip(0.75 + 1.6 * (h - blur(h, max(2, int(2.0 / cm)))), 0.3, 1.1)
    light = np.dstack([1.55 * lit * k for k in (1.0, 0.94, 0.85)]) + sky[..., None] * np.array([0.42, 0.47, 0.56])
    return colour * light


def film(c):
    """Bright parts roll off, as in a photograph and as in the game's picture.  By brightness, so that colours stay as they are."""
    light = np.maximum((c * np.array([0.3, 0.59, 0.11])).sum(-1, keepdims=True), 1e-4)
    x = light * (0.20 / np.percentile(light, 60)) ** 0.7
    return srgb(c / light * np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1) ** 1.15)


def save(im, name):
    Image.fromarray((np.clip(im, 0, 1) * 255 + 0.5).astype("uint8")).resize((SIZE, SIZE), Image.LANCZOS).save(os.path.join(OUT, name), quality=86, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for f in glob.glob(os.path.join(OUT, "*.jpg")):
        os.remove(f)
    rng, made, count = np.random.default_rng(5), [], 0
    for material, (scans, views) in PAIRS.items():
        if not any(glob.glob(os.path.join(a.game, f"*_{view}.png")) for view, _ in views):
            print(f"{material}: no picture from the game yet")
            continue
        real, game = [], []
        for name, wide, deep in scans:
            colour, h = load(name)
            for side in (1, -1):
                n = h.shape[0]
                size = int(min(n, n * WIDE / wide))
                x, y = rng.integers(0, n - size + 1), rng.integers(0, n - size + 1)
                piece = film(in_the_sun(colour, h, wide, deep, side))[y:y + size, x:x + size]
                count += 1
                save(piece, f"{count:02d}.jpg"); real.append(f"{count:02d}.jpg")
        for view, centres in views:
            for f in glob.glob(os.path.join(a.game, f"*_{view}.png")):
                im = np.asarray(Image.open(f).convert("RGB")).astype("float32") / 255
                size = int(WIDE * im.shape[1] / 2 / np.tan(np.radians(VIEW / 2)) / FAR)
                for cx, cy in centres:
                    x, y = int(cx * im.shape[1] - size / 2), int(cy * im.shape[0] - size / 2)
                    count += 1
                    save(im[y:y + size, x:x + size], f"{count:02d}.jpg"); game.append(f"{count:02d}.jpg")
        if real and game:
            made.append(dict(material=material, real=real, game=game))
            print(f"{material}: {len(real)} real, {len(game)} from the game")
    json.dump(made, open(os.path.join(OUT, "pairs.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
