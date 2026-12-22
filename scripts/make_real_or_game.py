"""What the "Real or game?" page needs.

    python scripts/make_real_or_game.py --scans
    python scripts/make_real_or_game.py --game <folder of village 1> <folder of village 2> ...

**--scans.** The page makes most of its pictures itself (pages/assets/real-worker.js): a real one is cut out of a scanned photograph at a
random place, the other one comes from the village's network, and both get the same sun from their height.  This writes the scans for it,
colour and height, and materials.json, which says what the network calls each one and how deep its relief goes.  The network itself comes
from scripts/export_web.py (pages/assets/model_village).

**--game.** Pictures of whole walls in the game cannot be made in a browser, so those are cut out here.  Each folder holds the pictures of
one run with -VillageTour -VillageFaces -VillagePlain; a number at the end of its name is the seed.  The photographs beside them get a sun
from the side as well, since a wall in the game stands in the sun: otherwise the light alone would tell the two apart.  Both kinds are cut to
the same size in centimetres and saved the same way.  Writes pages/assets/real/*.jpg and pairs.json.  A picture is named after its content,
and pictures.json lists every one there ever was and how it was made, so that answers stored by the page still say what was seen after the
pictures have changed.

All photographs are from Poly Haven and CC0, except trail, soil, pine and dark_rock: those are the CC0 examples in assets/.
"""
import argparse
import datetime
import glob
import hashlib
import io
import json
import os
import re
import sys

import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
# What the page makes itself: name on the page, the network's name for it, scan (the network learned from the same one)
LIVE = [("brick", "random_bricks_thick", POLY), ("clay roof tiles", "clay_roof_tiles_02", POLY), ("cobblestones", "cobblestone_floor_08", POLY), ("rock", "dark_rock", "assets/"),
        ("soil", "soil", "assets/"), ("trail", "trail", "assets/"), ("pine", "pine", "assets/")]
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
    """Bright parts roll off, as in a photograph (as in real-worker.js)."""
    light = (c * np.array([0.3, 0.59, 0.11])).sum(-1)
    return srgb(1 - np.exp(-1.2 * c * (0.2 / max(np.percentile(light, 60), 1e-4)) ** 0.7))


def save(im, known, **about):
    """Writes the picture, notes how it was made, and returns its name."""
    f = io.BytesIO()
    Image.fromarray((np.clip(im, 0, 1) * 255 + 0.5).astype("uint8")).resize((SIZE, SIZE), Image.LANCZOS).save(f, "JPEG", quality=86, optimize=True)
    name = hashlib.sha1(f.getvalue()).hexdigest()[:10]
    with open(os.path.join(OUT, name + ".jpg"), "wb") as out:
        out.write(f.getvalue())
    known.setdefault(name, dict(about, made=datetime.date.today().isoformat()))
    return name


def scans():
    """The photographs as the page reads them.  Height is stretched as it was for the network, to 256 levels, which is what the page also keeps of the network's."""
    from export_unreal_village import RELIEF
    folder = os.path.join(OUT, "scans")
    os.makedirs(folder, exist_ok=True)
    for _, name, where in LIVE:
        Image.open(os.path.join(ROOT, where + name + "_diff.png")).convert("RGB").save(os.path.join(folder, name + ".jpg"), quality=92, optimize=True)
        h = np.asarray(Image.open(os.path.join(ROOT, where + name + "_disp.png"))).astype("float32")
        h = h if h.ndim == 2 else h[..., 0]
        low, high = np.quantile(h, [0.01, 0.99])
        Image.fromarray((np.clip((h - low) / (high - low), 0, 1) * 255 + 0.5).astype("uint8")).save(os.path.join(folder, name + "_height.png"), optimize=True)
    with open(os.path.join(ROOT, "pages", "assets", "model_village", "model.bin"), "rb") as f:
        model = hashlib.sha1(f.read()).hexdigest()[:6]
    json.dump(dict(model=model, materials=[dict(name=n, net=net, scan=net, relief=RELIEF[net]) for n, net, _ in LIVE]), open(os.path.join(OUT, "materials.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scans", action="store_true")
    ap.add_argument("--game", nargs="+")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.scans:
        scans()
    if not a.game:
        return
    for f in glob.glob(os.path.join(OUT, "*.jpg")):
        os.remove(f)
    path = os.path.join(OUT, "pictures.json")
    known = json.load(open(path)) if os.path.exists(path) else {}
    rng, made = np.random.default_rng(5), []
    for material, (photos, views) in PAIRS.items():
        shots = [(view, centres, f) for view, centres in views for folder in a.game for f in glob.glob(os.path.join(folder, f"*_{view}.png"))]
        if not shots:
            print(f"{material}: no picture from the game yet")
            continue
        real, game = [], []
        for name, wide, deep in photos:
            colour, h = load(name)
            n = h.shape[0]
            size = int(min(n, n * WIDE / wide))
            lit = {side: film(in_the_sun(colour, h, wide, deep, side)) for side in (1, -1)}
            for k in range(6 // len(photos)):
                side, x, y = 1 - 2 * (k % 2), int(rng.integers(0, n - size + 1)), int(rng.integers(0, n - size + 1))
                real.append(save(lit[side][y:y + size, x:x + size], known, kind="photo", material=material, scan=os.path.basename(name), cut=[x, y, size], sun=side))
        for view, centres, f in shots:
            im = np.asarray(Image.open(f).convert("RGB")).astype("float32") / 255
            size = int(WIDE * im.shape[1] / 2 / np.tan(np.radians(VIEW / 2)) / FAR)
            seed = re.search(r"(\d+)$", os.path.basename(os.path.dirname(f)))
            for cx, cy in centres:
                x, y = int(cx * im.shape[1] - size / 2), int(cy * im.shape[0] - size / 2)
                game.append(save(im[y:y + size, x:x + size], known, kind="game", material=material, village=int(seed[1]) if seed else None, view=view, cut=[x, y, size]))
        made.append(dict(material=material, real=sorted(set(real)), game=sorted(set(game))))
        print(f"{material}: {len(real)} photographs, {len(game)} from the game")
    json.dump(made, open(os.path.join(OUT, "pairs.json"), "w"), indent=1)
    json.dump(known, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
