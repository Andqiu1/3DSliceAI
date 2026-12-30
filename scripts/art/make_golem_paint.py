"""Draw what the painted parts of the village's golems are made of: iron, leather, cloth, rope, leaves ..., by sums, not from photographs.

    python scripts/art/make_golem_paint.py

Writes unreal/Village/Art/golem_paint.png, 1024 x 1024: sixteen squares that repeat, in the order of `Made` in VillageGolemBody.cpp.
Each lies in a rim of itself, so that its neighbours do not show when it is drawn small.  Red says how light a place is (half is
"as the vertices are coloured"), green and blue how the surface leans, alpha how rough it is.
"""
import os

import numpy as np
from PIL import Image

CELL, RIM, FINE = 256, 16, 2
N = CELL - 2 * RIM
n = N * FINE
Y, X = (np.mgrid[0:n, 0:n] + 0.5) / n                   # X to the right, Y down, 0 to 1
TAU = 2 * np.pi


def smooth(t):
    return t * t * (3 - 2 * t)


def clouds(seed, a, b=None, x=X, y=Y):
    """Soft noise from -1 to 1 with a by b lumps, that repeats."""
    b = b or a
    g = np.random.default_rng(seed).uniform(-1, 1, (b, a))
    u, v = (x % 1) * a, (y % 1) * b
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    p, q = smooth(u - i), smooth(v - j)
    at = lambda di, dj: g[(j + dj) % b, (i + di) % a]
    return (at(0, 0) * (1 - p) + at(1, 0) * p) * (1 - q) + (at(0, 1) * (1 - p) + at(1, 1) * p) * q


def rich(seed, a, b=None, times=4):
    b = b or a
    return sum(clouds(seed + k, a * 2 ** k, b * 2 ** k) * 0.5 ** k for k in range(times)) / 1.6


def cells(seed, a, x=X, y=Y, loose=0.8):
    """The distances to the nearest and to the second of a by a scattered points, in cells, and the number of the nearest."""
    r = np.random.default_rng(seed)
    px, py = r.uniform(0, loose, (a, a)) + (1 - loose) / 2, r.uniform(0, loose, (a, a)) + (1 - loose) / 2
    u, v = (x % 1) * a, (y % 1) * a
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    near, second, who = np.full(x.shape, 9.0), np.full(x.shape, 9.0), np.zeros(x.shape, int)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            I, J = i + di, j + dj
            d = np.hypot(I + px[J % a, I % a] - u, J + py[J % a, I % a] - v)
            closer = d < near
            second = np.where(closer, near, np.minimum(second, d))
            who = np.where(closer, (J % a) * a + I % a, who)
            near = np.where(closer, d, near)
    return near, second, who


def own(seed, who, k):
    return np.random.default_rng(seed).uniform(-1, 1, k * k)[who]


# Each gives: how light (1 is as coloured), how high (in parts of the square), how rough.

def mineral():
    c, _, _ = cells(2, 14)
    return 1 + 0.28 * rich(1, 5) + 0.12 * rich(5, 40, times=2), 0.010 * rich(1, 5) - 0.006 * np.clip(0.35 - c, 0, 1), 0.88 + 0.08 * rich(3, 8)


def iron():
    c, s, who = cells(11, 7)                            # the marks of a smith's hammer
    rust = np.clip(1.8 * rich(14, 4) - 0.25, 0, 1)
    return 1 + 0.16 * own(12, who, 7) + 0.10 * rich(13, 16) - 0.22 * rust, 0.045 * np.minimum(c, 0.62) ** 2 + 0.004 * rust * rich(15, 32, times=2), 0.46 + 0.30 * rust + 0.05 * rich(16, 24)


def brass():
    c, s, who = cells(21, 8)
    worn = np.clip(1.6 * rich(22, 3) - 0.1, 0, 1)
    return 1 + 0.12 * own(24, who, 8) - 0.34 * worn + 0.06 * rich(23, 20), 0.030 * np.minimum(c, 0.6) ** 2, 0.36 + 0.34 * worn


def leather():
    x, y = X + 0.006 * clouds(30, 9), Y + 0.006 * clouds(31, 9)
    c, s, who = cells(32, 22, x, y)
    crease = np.clip((s - c) / 0.22, 0, 1)
    return 0.82 + 0.24 * crease + 0.18 * rich(33, 4) + 0.05 * own(34, who, 22), 0.008 * smooth(crease) + 0.010 * rich(33, 4), 0.62 - 0.10 * crease + 0.08 * rich(35, 6)


def cloth():
    k = 26
    u, v = X * k, Y * k
    over = (np.floor(u) + np.floor(v)) % 2 == 0         # one thread over, one under
    a, b = np.abs(np.sin(np.pi * u)), np.abs(np.sin(np.pi * v))
    high = np.where(over, a * (0.55 + 0.45 * b), b * (0.55 + 0.45 * a))
    thread = np.where(over, clouds(40, k, 3), clouds(41, 3, k))
    return 0.66 + 0.46 * high + 0.10 * thread + 0.16 * rich(42, 3), 0.011 * high + 0.012 * rich(43, 3, times=2), 0.93 + 0 * X


def rope():
    s = (3 * X + 3 * Y) % 1                             # three strands that turn round it
    round_ = np.sqrt(np.clip(1 - (2 * s - 1) ** 2, 0, 1))
    hair = np.sin(TAU * (24 * X - 12 * Y)) + 0.6 * np.sin(TAU * (43 * X - 21 * Y + 0.5 * clouds(50, 5)))
    return 0.52 + 0.52 * round_ + 0.07 * hair + 0.14 * rich(51, 5), 0.055 * round_ + 0.0022 * hair, 0.92 + 0 * X


def wood():
    ring = 9 * Y + 0.55 * clouds(60, 2, 3) + 0.25 * clouds(61, 4, 6)
    late = ((ring % 1) ** 3)
    fibre = clouds(62, 5, 90) + 0.6 * clouds(63, 9, 150)
    return 1.06 - 0.34 * late + 0.11 * fibre + 0.10 * rich(64, 3), 0.005 * fibre - 0.010 * late, 0.70 + 0.12 * late


def leaf():
    """One leaf: its stalk at the left, its tip at the right."""
    v = np.abs(Y - 0.5)
    mid = np.exp(-(v / 0.012) ** 2)
    side = np.abs(((X - 0.75 * v) * 9) % 1 - 0.5)
    veins = np.exp(-(side / 0.06) ** 2) * (v > 0.01)
    c, s, _ = cells(70, 26)
    fine = np.clip((s - c) / 0.2, 0, 1)
    puff = np.sin(np.pi * np.clip((((X - 0.75 * v) * 9 + 0.5) % 1), 0, 1))
    light = 0.86 + 0.20 * puff + 0.40 * mid + 0.22 * veins + 0.06 * fine + 0.16 * rich(71, 3)
    return light, 0.012 * puff - 0.016 * mid - 0.008 * veins + 0.002 * fine, 0.60 + 0.10 * rich(72, 6)


def petal():
    v = Y - 0.5
    line = np.sin(TAU * 13 * (v / (0.35 + 0.65 * X)) + 0.7 * clouds(80, 3))
    return 0.72 + 0.42 * X + 0.09 * line + 0.08 * rich(81, 4), 0.004 * line, 0.70 + 0 * X


def moss():
    c, _, who = cells(90, 24, loose=1.0)
    d, _, _ = cells(91, 11, loose=1.0)
    tip = np.clip(1 - 1.35 * c, 0, 1)
    return 0.56 + 0.62 * tip + 0.22 * np.clip(1 - d, 0, 1) + 0.12 * own(92, who, 24), 0.018 * tip + 0.040 * np.clip(1 - d, 0, 1), 0.97 + 0 * X


def fungus():
    c, _, who = cells(100, 7, loose=1.0)
    spot = smooth(np.clip((0.34 + 0.10 * own(101, who, 7) - c) / 0.07, 0, 1))
    ring = np.sin(TAU * (6 * Y + 0.25 * clouds(102, 4)))
    return 0.92 + 0.09 * ring + 0.75 * spot + 0.12 * rich(103, 6), 0.010 * spot + 0.003 * ring, 0.52 + 0.30 * spot


def glow():
    """The eyes: cut glass with a light behind it."""
    c, s, who = cells(110, 6)
    edge = np.clip((s - c) / 0.16, 0, 1)
    return 0.66 + 0.34 * edge + 0.22 * own(111, who, 6) + 0.10 * rich(112, 5), 0.02 * c, 0.3 + 0 * X


def bark():
    x, y = X + 0.03 * clouds(120, 3, 5), Y + 0.05 * clouds(121, 5, 3)
    c, s, who = cells(122, 9, x * 1.0, y)
    plate = np.clip((s - c) / 0.30, 0, 1)
    groove = clouds(123, 4, 48)
    return 0.56 + 0.52 * plate + 0.16 * groove + 0.12 * own(124, who, 9), 0.040 * smooth(plate) + 0.006 * groove, 0.94 + 0 * X


def glass():
    wave = rich(130, 3, times=2)
    dust = np.clip(2.2 * rich(131, 5) - 0.4, 0, 1)
    return 1 + 0.35 * wave + 1.1 * dust, 0.020 * wave, 0.14 + 0.5 * dust


def steel():
    brushed = clouds(140, 3, 100) + 0.7 * clouds(141, 5, 170)
    nick = np.clip(-3.0 * clouds(142, 9, 13) - 1.9, 0, 1)
    return 1 + 0.13 * brushed + 0.10 * rich(143, 3) - 0.35 * nick, 0.0016 * brushed - 0.008 * nick, 0.34 + 0.06 * brushed + 0.3 * nick


def lichen():
    c, s, who = cells(150, 5, X + 0.03 * clouds(152, 9), Y + 0.03 * clouds(153, 9), loose=1.0)
    ring = np.sin(26 * c) * np.exp(-2 * c)
    crumb, _, _ = cells(154, 34, loose=1.0)
    return 0.80 + 0.22 * ring + 0.30 * np.clip(0.7 - crumb, 0, 1) + 0.16 * own(151, who, 5), 0.010 * ring + 0.010 * np.clip(0.7 - crumb, 0, 1), 0.95 + 0 * X


ALL = [mineral, iron, brass, leather, cloth, rope, wood, leaf, petal, moss, fungus, glow, bark, glass, steel, lichen]


def small(a):
    return a.reshape(N, FINE, N, FINE).mean((1, 3))


def main():
    sheet = np.zeros((4 * CELL, 4 * CELL, 4))
    for k, make in enumerate(ALL):
        light, high, rough = make()
        light = light / light.mean() if make not in (leaf, petal) else light
        # The slope, over the edge into the next square; the picture's y runs down.
        sx = (np.roll(high, -1, 1) - np.roll(high, 1, 1)) * n / 2
        sy = (np.roll(high, -1, 0) - np.roll(high, 1, 0)) * n / 2
        steep = 1 / np.sqrt(1 + sx * sx + sy * sy)
        tile = np.stack([small(np.clip(0.5 * light, 0, 1)), 0.5 - 0.5 * small(sx * steep), 0.5 - 0.5 * small(sy * steep), small(np.clip(rough, 0.05, 1))], -1)
        tile = np.pad(tile, ((RIM, RIM), (RIM, RIM), (0, 0)), "edge" if make in (leaf, petal) else "wrap")
        j, i = divmod(k, 4)
        sheet[j * CELL:(j + 1) * CELL, i * CELL:(i + 1) * CELL] = tile
    path = os.path.join(os.path.dirname(__file__), "..", "..", "unreal", "Village", "Art", "golem_paint.png")
    Image.fromarray((np.clip(sheet, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA").save(path, optimize=True)
    print("wrote", os.path.normpath(path), os.path.getsize(path) // 1024, "kB")
    return sheet


if __name__ == "__main__":
    main()
