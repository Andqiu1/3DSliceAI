"""Draw the plants of the village game: eight tufts of grass and eight twigs with leaves, by sums, not from photographs.

    python scripts/art/make_village_plants.py

Writes unreal/Village/Art/plants.png, 2048 x 512: grass above, twigs below.  Red says how light a place is, green how withered,
alpha where the plant is.  The colour itself comes from the village (VillageScenery.cpp).
"""
import os

import numpy as np
from PIL import Image

CELL, FINE, MARGIN = 256, 3, 0.03


def number(k, s, c):
    x = np.sin(k * 12.9898 + s * 78.233 + c * 37.719) * 43758.5453
    return x - np.floor(x)


def grass(x, y, s):
    there, light, dry = np.zeros_like(x), np.full_like(x, 0.75), np.zeros_like(x)
    for k in range(13):
        root, tall = 0.5 + 0.48 * (number(k, s, 1) - 0.5), 0.45 + 0.55 * number(k, s, 3)
        lean, t = number(k, s, 2) - 0.5 + 0.9 * (root - 0.5), y / tall
        on = (t < 1) & (np.abs(x - root - lean * t * t * tall * 0.75) < 0.026 * (1 - 0.93 * t) * (0.7 + 0.6 * number(k, s, 4)))
        there[on], light[on], dry[on] = 1, ((0.72 + 0.5 * number(k, s, 5)) * (0.42 + 0.75 * t))[on], number(k, s, 6) > 0.8
    return there, light, dry


def twig(x, y, s):
    there, light, dry = np.zeros_like(x), np.full_like(x, 0.9), np.zeros_like(x)
    stem = (np.abs(x - 0.5 - 0.06 * np.sin(3 * y + s)) < 0.012 * (1.2 - y)) & (y < 0.8)
    there[stem], light[stem] = 1, 0.45
    for k in range(10):
        up = 0.08 + 0.08 * (k + 0.5 * number(k, s, 1))
        turn = (1 if k % 2 else -1) * (0.5 + 0.9 * number(k, s, 2)) * (1.15 - 0.8 * up)
        long = 0.30 * (1.05 - 0.45 * up) * (0.8 + 0.4 * number(k, s, 3))
        px, py = (x - 0.5 - 0.06 * np.sin(3 * up + s)) / long, (y - up) / long
        u, v = px * np.sin(turn) + py * np.cos(turn), px * np.cos(turn) - py * np.sin(turn)
        on = (u > 0) & (u < 1) & (np.abs(v) < 0.61 * np.sqrt(np.clip(u, 0, 1)) * (1 - u))
        there[on] = 1
        light[on] = ((0.7 + 0.5 * number(k, s, 4)) * (0.8 + 0.35 * u) * np.where(np.abs(v) < 0.03, 0.7, np.where(v > 0, 1.1, 0.92)))[on]
        dry[on] = 0.5 * (number(k, s, 7) > 0.85)
    return there, light, dry


def main():
    n = CELL * FINE
    y, x = np.mgrid[0:n, 0:n]
    x, y = ((x + 0.5) / n - MARGIN) / (1 - 2 * MARGIN), (1 - (y + 0.5) / n - MARGIN) / (1 - 2 * MARGIN)
    y = np.maximum(y, 0)
    rows = []
    for draw in (grass, twig):
        cells = []
        for s in range(8):
            there, light, dry = draw(x, y, float(s))
            small = lambda a: a.reshape(CELL, FINE, CELL, FINE).mean((1, 3))
            a = small(there)
            inside = lambda v, rest: np.where(a > 0, small(v * there) / np.maximum(a, 1e-6), rest)
            cells.append(np.dstack([inside(light, light[0, 0]) / 1.4, inside(dry, 0), np.zeros_like(a), a]))
        rows.append(np.hstack(cells))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "unreal", "Village", "Art", "plants.png")
    Image.fromarray((np.clip(np.vstack(rows), 0, 1) * 255 + 0.5).astype("uint8"), "RGBA").save(out, optimize=True)
    print(f"{out}: {os.path.getsize(out) / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
