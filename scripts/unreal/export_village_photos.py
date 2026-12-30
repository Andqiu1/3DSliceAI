"""Pack the five real photographs of old walls and roofs for the village game (unreal/Village).

    python scripts/unreal/export_village_photos.py --out C:/path/to/MyProject/VillageData

The photographs are scans from Poly Haven (CC0): mossy_stone_wall, mossy_brick, mossy_sandstone, grey_roof_tiles_02,
random_bricks_thick.  They lie in unreal/Village/Photos as <name>_diff.jpg (colour) and <name>_disp.png (height), with
units.json: where in each photograph the single stones, bricks and slates are, as rectangles from joint to joint (left, top,
right, bottom, in pixels of 1024).

No network is trained on them.  The game cuts the stones out and lays them into the joints its walls break along
(FVillageTextures::Lay), other ones for every seed.  This script only scales each photograph to the size it will have there.

  photos.bin      for each: the slice it fills, its joints, its stones, and its pixels (colour and height, 8 bit)
  textures.json   gets the joints, the relief and the mean colour of those slices, for the walls and their material
"""
import argparse
import json
import os
import struct

import numpy as np
from PIL import Image

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "unreal", "Village", "Photos")
# slice: photograph, its width in cm, stones across and down in one texture, shift of a row, width of the texture in cm, depth of
# its relief in pixels, how light its stone and its moss are, how green, how colourful; how much the stones differ in length;
# which walls are laid alike; "bare" takes the moss off, "red" takes only the red bricks, "" leaves the photograph as it is.  Stones, shift and lengths are those
# of stuffOf in VillageBreak.cpp, since walls break along the joints.
SLICES = {
    0: ("mossy_stone_wall", 200, 7, 14, 0.5, 200, 17, 0.92, 1.0, 1.0, 0.72, 0.24, 16, "bare"),
    1: ("random_bricks_thick", 200, 13, 36, 0.5, 300, 9, 0.46, 0.45, 0.35, 1.2, 0.05, 1, "red"),
    2: ("mossy_sandstone", 190, 4, 8, 0.5, 230, 14, 0.95, 0.95, 0.8, 0.72, 0.22, 17, "bare"),
    6: ("grey_roof_tiles_02", 150, 12, 14, 0.5, 240, 9, 0.80, 0.80, 1.0, 1.0, 0.08, 6, ""),
    16: ("mossy_stone_wall", 200, 7, 14, 0.5, 200, 17, 0.92, 1.0, 1.0, 0.70, 0.24, 16, ""),
    17: ("mossy_sandstone", 190, 4, 8, 0.5, 230, 14, 0.95, 0.95, 0.8, 0.58, 0.22, 17, ""),
    18: ("mossy_stone_wall", 200, 8, 12, 0.5, 230, 18, 0.80, 0.9, 0.9, 0.95, 0.28, 18, "bare"),
    19: ("mossy_stone_wall", 200, 7, 14, 0.5, 235, 15, 0.72, 0.9, 0.9, 0.30, 0.24, 16, "bare"),
    20: ("mossy_brick", 145, 13, 36, 0.5, 300, 10, 2.9, 1.05, 0.55, 1.0, 0.05, 20, ""),
    21: ("random_bricks_thick", 200, 9, 28, 0.5, 230, 11, 0.95, 0.9, 0.55, 0.90, 0.08, 21, ""),
}
MORTAR = np.array([0.245, 0.222, 0.182], "float32")
TILE = 1024


def linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def scaled(a, size):
    return np.dstack([np.asarray(Image.fromarray(a[..., k].astype("float32")).resize((size, size), Image.LANCZOS)) for k in range(a.shape[2])])


def blur(a, sigma):
    """Gaussian blur of a picture that repeats."""
    a = a if a.ndim == 3 else a[..., None]
    n = a.shape[0]
    f = np.exp(-2 * (np.pi * sigma * np.fft.fftfreq(n)) ** 2)
    k = f[:, None] * f[None, : n // 2 + 1]
    return np.stack([np.fft.irfft2(np.fft.rfft2(a[..., c]) * k, (n, n)) for c in range(a.shape[2])], -1).astype("float32")


def between(units, n):
    """1 where the joints are, 0 on the stones: the dents of a cut stone are as deep as its joints, but hold no mortar.  Rubble has joints as wide as its
    stones are rough, so there the height alone says where they are."""
    a = np.ones((n, n), "float32")
    for x0, y0, x1, y1 in units:
        inset = 0.15 * (y1 - y0)
        a[np.ix_(np.arange(int(y0 + inset), int(y1 - inset)) % n, np.arange(int(x0 + inset), int(x1 - inset)) % n)] = 0
    return blur(a, 3)[..., 0]


def without_moss(rgb, leafy, h, joints):
    """What is under the moss: lime mortar in the joints, and on a stone the colour of the rest of that stone.  The light and dark
    of the moss stays as grain, so that it does not look painted over."""
    m = np.clip((rgb[..., 1] - np.maximum(0.80 * rgb[..., 0], rgb[..., 2])) / np.maximum(rgb[..., 1], 1e-4) * 5, 0, 1)[..., None]
    m = np.maximum(m, leafy)
    grey = (rgb @ np.array([0.3, 0.59, 0.11], "float32"))[..., None]
    grain = np.clip(grey / np.maximum(blur(grey, 5), 1e-4), 0.55, 1.6)
    clean = blur(rgb * (1 - m), 9) / np.maximum(blur(1 - m, 9), 0.02)
    joint = np.clip((blur(h, 26)[..., 0] - h - 0.02) / 0.10, 0, 1)[..., None] * np.clip(1.4 * joints, 0, 1)[..., None]
    under = (clean * (1 - joint) + MORTAR * joint) * grain
    rest = rgb * (1 - 0.8 * joint) + MORTAR * grain * 0.8 * joint               # the joints without moss are as pale
    return rest * (1 - m) + under * m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = ap.parse_args().out
    units = json.load(open(os.path.join(HERE, "units.json")))
    path = os.path.join(out, "textures.json")
    made = json.load(open(path))
    parts = [struct.pack("<II", 0x32485056, len(SLICES))]                        # "VPH2"
    alike = {}
    for slot, (name, wide, across, down, bond, tile, relief, light, mossy, green, colour, vary, key, how) in SLICES.items():
        rgb = linear(np.asarray(Image.open(os.path.join(HERE, name + "_diff.jpg")).convert("RGB")).astype("float32") / 255)
        grey = rgb @ np.array([0.3, 0.59, 0.11], "float32")
        leafy = np.clip((rgb[..., 1] - np.maximum(0.9 * rgb[..., 0], rgb[..., 2])) / np.maximum(rgb[..., 1], 1e-4) * 5, 0, 1)[..., None]
        rgb = rgb + (grey[..., None] * np.array([1.0, 1.0, 0.72], "float32") - rgb) * leafy * (1 - green)
        rgb = (rgb + (grey[..., None] * np.array([1.06, 1.0, 0.86], "float32") - rgb) * (1 - colour)) * (light + (mossy - light) * leafy)
        h = np.asarray(Image.open(os.path.join(HERE, name + "_disp.png"))).astype("float32") / 255
        low, high = np.percentile(h, 0.5), np.percentile(h, 99.5)
        if how == "red":                                                          # salt and lime have made some of them white: less of that, and more of the clay
            pale = np.clip((rgb @ np.array([0.3, 0.59, 0.11], "float32"))[..., None] / 0.16 - 0.55, 0, 1) * np.clip((h - low) / (high - low) * 3 - 0.9, 0, 1)[..., None]
            rgb = rgb * (1 - 0.72 * pale) + np.array([0.215, 0.088, 0.054], "float32") * (0.35 + 0.65 * rgb.mean(-1, keepdims=True) / 0.16) * 0.72 * pale
            rgb = np.maximum(rgb, 0)
        if how == "bare":
            rgb = without_moss(rgb, leafy, np.clip((h - low) / (high - low), 0, 1), between(units[name], len(h)) if name == "mossy_sandstone" else np.ones_like(h))
        size = int(round(TILE * wide / tile))                                     # as large as it will be: 1 pixel to 1
        im = scaled(np.dstack([rgb, np.clip((h - low) / (high - low), 0, 1)]), size)
        im[..., :3] = srgb(im[..., :3])
        im = (np.clip(im, 0, 1) * 255 + 0.5).astype("uint8")
        u = np.array(units[name], "float32") * size / TILE
        tones = []
        for x0, y0, x1, y1 in u:
            ys, xs = np.arange(int(y0 + 0.3 * (y1 - y0)), int(y0 + 0.7 * (y1 - y0))) % size, np.arange(int(x0 + 0.2 * (x1 - x0)), int(x0 + 0.8 * (x1 - x0))) % size
            tones.append(im[np.ix_(ys, xs)][..., :3].mean((0, 1)) / 255)
        if how == "red":
            red = np.array(tones)
            pick = np.argsort(-red[:, 0] / red[:, 1:].mean(1))[:40]
            u, tones = u[pick], [tones[k] for k in pick]
        tones = alike.setdefault((name, key), tones)                              # stones are put together by colour: bare and mossy the same ones
        parts.append(struct.pack("<iiifiiif", slot, across, down, bond, size, len(u), key, vary) + u.astype("<f4").tobytes() + np.array(tones, "<f4").tobytes() + im.tobytes())
        m = made["materials"][slot]
        m.update(name=name, units=[across, down, bond, 0], vary=vary, relief=relief, mean=[round(float(x), 4) for x in srgb(rgb.mean((0, 1)))], photo=True)
        print(f"slice {slot}: {name}, {size} px, {len(u)} units, mean {m['mean']}")
    json.dump(made, open(path, "w"))
    with open(os.path.join(out, "photos.bin"), "wb") as f:
        f.write(b"".join(parts))
    print(f"photos.bin: {os.path.getsize(os.path.join(out, 'photos.bin')) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
