"""What the "Real or game?" page needs.

    python scripts/make_real_or_game.py --scans
    python scripts/make_real_or_game.py --game <folder of village 1> <folder of village 2> ...

**--scans.** The page makes most of its pictures itself (pages/assets/real-worker.js): a real one is cut out of a scanned photograph at a
random place, the other one comes from the village's network (or the shared one), and both get the same sun from their height.  This writes the scans for it,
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
# The roof tiles are taken wider than they were scanned, so that a tile is as large as one of the game.
PAIRS = {
    "brick": ([(VILLAGE + "mossy_brick", 145, 1.5), (POLY + "random_bricks_thick", 200, 2.0)], [("red_brick_front", [(0.5, 0.5)]), ("white_brick_front", [(0.56, 0.5)])]),
    "old stone wall": ([(VILLAGE + "mossy_stone_wall", 200, 3.5)], [("grey_stone_front", [(0.5, 0.5)]), ("field_stone_front", [(0.5, 0.5)]), ("old_brick_front", [(0.5, 0.5)])]),
    "cut stone": ([(VILLAGE + "mossy_sandstone", 190, 2.0)], [("cut_stone_front", [(0.55, 0.5), (0.81, 0.5)])]),
    "clay roof tiles": ([(POLY + "clay_roof_tiles_02", 330, 8.4)], [("clay_tiles_front", [(0.35, 0.5), (0.65, 0.5)])]),
    "slate roof": ([(VILLAGE + "grey_roof_tiles_02", 150, 1.2)], [("slate_front", [(0.35, 0.5), (0.65, 0.5)])]),
}
# What the page makes itself: name on the page, folder of the network under pages/assets, the network's name for it, scan (the network learned from
# the same one), depth of the relief in pixels of 1024 (None: as deep as in the game), and whether it may lie any way round.
# Sand is left out: the shared model gives it upright stripes at an even distance, which anyone would see at once.
LIVE = [("brick", "model_village", "random_bricks_thick", POLY + "random_bricks_thick", None, False), ("clay roof tiles", "model_village", "clay_roof_tiles_02", POLY + "clay_roof_tiles_02", None, False),
        ("cobblestones", "model_village", "cobblestone_floor_08", POLY + "cobblestone_floor_08", None, True), ("rock", "model_village", "dark_rock", "assets/dark_rock", None, True),
        ("soil", "model_village", "soil", "assets/soil", None, True), ("trail", "model_village", "trail", "assets/trail", None, True), ("pine", "model_village", "pine", "assets/pine", None, False),
        ("marble", "model_height", "marble", "assets/marble", 7, True), ("wood board", "model_height", "osb", "assets/osb", 4, True)]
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


SHUTTER = {(4, "white_brick_front", 0.56), (4, "cut_stone_front", 0.55)}             # seen by eye: village, view and piece with a shutter in it


def unfit(piece):
    """Why a picture from the game says nothing about its wall, or None."""
    if float((piece[..., 0] - piece[..., 2]).std()) * 255 < 1.5:
        return "Unreal's grey squares, the material was still compiling"
    light = piece.mean(-1)
    n = light.shape[0] // 4
    parts = light[:4 * n, :4 * n].reshape(4, n, 4, n).mean((1, 3))
    if light.mean() < 0.3:
        return "in the shade"
    if parts.min() < 0.7 * np.median(parts):
        return "an opening or a shadow in it"
    return None


def scans():
    """The photographs as the page reads them.  Height is stretched as it was for the network, to 256 levels, which is what the page also keeps of the network's."""
    from export_unreal_village import RELIEF
    folder = os.path.join(OUT, "scans")
    os.makedirs(folder, exist_ok=True)
    deep, live = {}, [(n, folder, net, scan, relief or RELIEF[net], free) for n, folder, net, scan, relief, free in LIVE]
    for path, relief in [(scan, relief) for _, _, _, scan, relief, _ in live] + [(path, 1024 * cm / wide) for photos, _ in PAIRS.values() for path, wide, cm in photos]:
        name = os.path.basename(path)
        if name in deep:
            continue
        deep[name] = round(float(relief), 1)
        colour = next(p for p in (os.path.join(ROOT, path + "_diff" + end) for end in (".png", ".jpg")) if os.path.exists(p))
        Image.open(colour).convert("RGB").save(os.path.join(folder, name + ".jpg"), quality=92, optimize=True)
        h = np.asarray(Image.open(os.path.join(ROOT, path + "_disp.png"))).astype("float32")
        h = h if h.ndim == 2 else h[..., 0]
        low, high = np.quantile(h, [0.01, 0.99])
        Image.fromarray((np.clip((h - low) / (high - low), 0, 1) * 255 + 0.5).astype("uint8")).save(os.path.join(folder, name + "_height.png"), optimize=True)
    version = {f: hashlib.sha1(open(os.path.join(ROOT, "pages", "assets", f, "model.bin"), "rb").read()).hexdigest()[:6] for f in dict.fromkeys(x[1] for x in live)}
    json.dump(dict(models={v: f + "/" for f, v in version.items()}, scans=deep,
                   materials=[dict(name=n, model=version[f], net=net, scan=os.path.basename(scan), relief=relief, free=free) for n, f, net, scan, relief, free in live],
                   walls={m: [dict(scan=os.path.basename(path), zoom=round(100 * 1024 * WIDE / wide / SIZE)) for path, wide, _ in photos] for m, (photos, _) in PAIRS.items()}),
              open(os.path.join(OUT, "materials.json"), "w"), indent=1)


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
                piece = im[y:y + size, x:x + size]
                wrong = "a shutter in it" if seed and (int(seed[1]), view, cx) in SHUTTER else unfit(piece)
                if wrong:
                    print(f"  left out, {wrong}: {os.path.basename(os.path.dirname(f))} {view} at {cx}")
                    continue
                game.append(save(piece, known, kind="game", material=material, village=int(seed[1]) if seed else None, view=view, cut=[x, y, size]))
        made.append(dict(material=material, real=sorted(set(real)), game=sorted(set(game))))
        print(f"{material}: {len(real)} photographs, {len(game)} from the game")
    json.dump(made, open(os.path.join(OUT, "pairs.json"), "w"), indent=1)
    json.dump(known, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
