"""Turns the 3D scan of a hand into the hands of the village game: thinned, given bones, bent into the poses the game shows.

The scan is "Hand" by Artec 3D (https://www.artec3d.com/3d-models/hand), CC BY 4.0: a left hand, held still with spread
fingers.  Its WRL file has no colours; the skin is painted here from its shape.

    g++ -O2 -std=c++17 -o slim_mesh scripts/art/slim_mesh.cpp
    ./slim_mesh Hand.wrl full.bin 100000000
    ./slim_mesh Hand.wrl slim.bin 16000
    python scripts/art/make_village_hands.py --full full.bin --slim slim.bin --out assets/village/hands.bin

The result is in the repository, so this is only needed to change the hands.
"""
import argparse
import struct
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree

# Joints as seen from the back of the hand, in mm: aside (to the thumb), along the fingers.  Found by eye on the knuckle folds.
PIXELS = 859 / 900 * 4.6194                    # of the picture they were read from, per mm
CHAINS = {                                     # tip, end joint, middle joint, knuckle
    "little": [(988, 163), (997, 233), (1012, 318), (1036, 428)],
    "ring": [(1122, 60), (1121, 148), (1112, 265), (1112, 398)],
    "middle": [(1258, 26), (1257, 118), (1245, 228), (1204, 382)],
    "index": [(1378, 81), (1367, 158), (1334, 252), (1284, 398)],
    "thumb": [(1611, 540), (1508, 553), (1398, 603), (1262, 706)],
}
SIZE = 1.10                                    # it was a small hand
WRIST = 745                                    # the fold of the wrist in that picture

# How far each joint bends in every pose, in degrees: knuckle, middle, end; for the thumb root, middle, end; then how far
# the fingers close up sideways (1: side by side).
POSES = {
    "open": dict(little=(8, 10, 6), ring=(5, 9, 6), middle=(4, 9, 6), index=(3, 9, 5), thumb=(6, 6, 6), close=0.45),
    "loose": dict(little=(34, 34, 18), ring=(30, 34, 18), middle=(26, 32, 16), index=(20, 28, 14), thumb=(18, 14, 14), close=0.8),
    "hold": dict(little=(46, 40, 22), ring=(44, 42, 24), middle=(42, 42, 24), index=(40, 38, 20), thumb=(20, 18, 18), close=0.6),
    "shut": dict(little=(78, 88, 46), ring=(76, 92, 48), middle=(74, 92, 48), index=(70, 88, 44), thumb=(25, 16, 30), close=1.0),
}


def load(path):
    b = Path(path).read_bytes()
    n, m = np.frombuffer(b, "<i4", 2)
    v = np.frombuffer(b, "<f4", n * 6, 8).reshape(n, 6).astype(float)
    return v[:, :3], v[:, 3:], np.frombuffer(b, "<i4", m * 3, 8 + n * 24).reshape(m, 3)


def turning(axis, angle):
    """Rotation about an axis, right-handed in these coordinates."""
    x, y, z = axis / np.linalg.norm(axis)
    c, s = np.cos(angle), np.sin(angle)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * k + (1 - c) * k @ k


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--full", required=True)
    a.add_argument("--slim", required=True)
    a.add_argument("--out", required=True)
    a = a.parse_args()
    full, full_n, full_t = load(a.full)
    p, n, t = load(a.slim)

    # X along the fingers, Y to the thumb, Z out of the back of the hand: as the game holds a left hand (its Y is to the right).
    middle = full.mean(0)
    axes = np.linalg.svd(full[::7] - full[::7].mean(0), full_matrices=False)[2]
    x = axes[0] * np.sign(axes[0] @ np.array([0.186, 0.98, -0.069]))
    y = axes[1] * np.sign(axes[1] @ np.array([-0.978, 0.192, 0.080]))
    z = np.cross(y, x)
    frame = np.stack([x, y, z])
    full, full_n, p, n = (full - middle) @ frame.T, full_n @ frame.T, (p - middle) @ frame.T, n @ frame.T
    centre = [(full[:, k].max() + full[:, k].min()) / 2 for k in (0, 1)]
    spot = lambda u, v: np.array([centre[0] + (429.5 - v) / PIXELS, centre[1] + (u - 858.7 - 429.5) / PIXELS])

    tree = cKDTree(full[:, :2])
    chains = {}
    for name, points in CHAINS.items():
        c = []
        for u, v in points:
            at = spot(u, v)
            near = full[tree.query_ball_point(at, 3.0)]
            if not len(near):
                near = full[tree.query(at, 60)[1]]
            c.append(np.array([*at, 0.55 * near[:, 2].min() + 0.45 * near[:, 2].max()]))
        chains[name] = c[::-1]                 # from the knuckle to the tip

    # Which bone moves which point: the nearest one, evened out over the skin.
    bones, owner = [], []                      # (from, to), (finger, how far out: 0 the palm)
    wrist = np.array([spot(1120, WRIST)[0], spot(1120, WRIST)[1], p[:, 2].mean() - 2])
    for name, c in chains.items():
        bones.append((wrist if name != "thumb" else wrist + np.array([6, 8, 0]), c[0]))
        owner.append((name, 0))
        for k in range(3):
            bones.append((c[k], c[k + 1]))
            owner.append((name, k + 1))
    far = []
    for f, to in bones:
        d = to - f
        s = np.clip((p - f) @ d / (d @ d), 0, 1)
        far.append(np.linalg.norm(p - f - s[:, None] * d, axis=1))
    far = np.array(far).T
    weight = np.zeros_like(far)
    weight[np.arange(len(p)), far.argmin(1)] = 1
    i, j = t[:, [0, 1, 2]].ravel(), t[:, [1, 2, 0]].ravel()
    net = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(p),) * 2).tocsr()
    net = ((net + net.T) > 0).astype(float)
    even = diags(1 / np.maximum(net.sum(1).A1 if hasattr(net.sum(1), "A1") else np.asarray(net.sum(1)).ravel(), 1)) @ net
    for _ in range(26):
        weight = 0.4 * weight + 0.6 * (even @ weight)
    # A finger's skin follows its own bones only: the smoothing must not carry it over to the next finger.
    weight[weight < 0.02] = 0
    weight /= weight.sum(1, keepdims=True)

    def posed(pose):
        turn, move = [None] * len(bones), [None] * len(bones)
        for name, c in chains.items():
            k0 = owner.index((name, 0))
            turn[k0], move[k0] = np.eye(3), np.zeros(3)
            if name == "thumb":
                # It swings in front of the palm, then bends towards it.
                along = c[2] - c[0]
                swing = turning(np.array([1.0, 0.25, 0.0]), np.radians(-1.5 * pose[name][0]))
                fold = turning(np.array([0.0, 0.0, 1.0]), np.radians(-0.9 * pose[name][0]))
                R, base = swing @ fold, c[0]
                bend = np.cross(R @ along, np.array([0.35, -0.9, -0.55]))
                T = c[0] - R @ c[0]
                turn[k0 + 1], move[k0 + 1] = R, T
                for k in (1, 2):
                    pivot = R @ c[k] + T
                    B = turning(bend, np.radians(pose[name][k]))
                    R, T = B @ R, B @ T + pivot - B @ pivot
                    turn[k0 + 1 + k], move[k0 + 1 + k] = R, T
                continue
            along = c[3] - c[0]
            aside = np.arctan2(along[1], along[0])
            want = {"little": -0.075, "ring": -0.02, "middle": 0.02, "index": 0.06}[name]
            R = turning(np.array([0.0, 0.0, 1.0]), (want - aside) * pose["close"])
            T = c[0] - R @ c[0]
            for k in range(3):
                pivot = R @ c[k] + T
                way = R @ (c[k + 1] - c[k])
                axis = np.cross(way, np.array([0.0, 0.0, -1.0]))
                if k == 0:
                    first = axis
                B = turning(first, np.radians(pose[name][k]))
                R, T = B @ R, B @ T + pivot - B @ pivot
                turn[k0 + 1 + k], move[k0 + 1 + k] = R, T
        q = sum(weight[:, [k]] * (p @ turn[k].T + move[k]) for k in range(len(bones)))
        m = sum(weight[:, [k]] * (n @ turn[k].T) for k in range(len(bones)))
        return q, m / np.linalg.norm(m, axis=1, keepdims=True)

    # The skin's colour from the shape: folds are darker and redder, knuckles and finger tips redder, nails paler and smooth.
    i, j = full_t[:, [0, 1, 2]].ravel(), full_t[:, [1, 2, 0]].ravel()
    net = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(full),) * 2).tocsr()
    even = diags(1 / np.asarray(net.sum(1)).ravel()) @ net
    fold = np.zeros(len(full))
    for rounds, share in ((6, 0.6), (40, 0.4)):
        q = full
        for _ in range(rounds):
            q = even @ q
        d = ((q - full) * full_n).sum(1)       # above the skin: a fold
        fold += share * d / np.percentile(np.abs(d), 92)
    close = cKDTree(full).query(p, 10)[1]
    fold = np.clip(fold[close].mean(1), -1.6, 1.8)
    grain = np.random.default_rng(3)
    mottled = np.zeros(len(p))
    for size, share in ((9.0, 0.6), (3.5, 0.4)):
        c = grain.normal(size=(500, 3)) * 60
        s = grain.normal(size=500)
        d2 = ((p[:, None, :] - c[None, :, :]) ** 2).sum(2)
        w = np.exp(-d2 / (2 * (2.2 * size) ** 2))
        mottled += share * (w @ s) / np.sqrt((w ** 2).sum(1) + 1e-6)
    red, nail, rim = np.zeros(len(p)), np.zeros(len(p)), np.zeros(len(p))
    for name, c in chains.items():
        tip = np.linalg.norm(p - c[3], axis=1)
        red = np.maximum(red, 0.8 * (1 - smooth(8, 24, tip)))
        for k in (0, 1, 2):
            red = np.maximum(red, (0.75 if k < 2 else 0.4) * (1 - smooth(6, 15, np.linalg.norm(p - c[k], axis=1))) * np.clip(n[:, 2] + 0.3, 0, 1))
        way = (c[2] - c[3]) / np.linalg.norm(c[2] - c[3])
        d = p - c[3]
        back, up = d @ way, np.array([0.0, 0.0, 1.0]) if name != "thumb" else np.array([-0.35, 0.1, 0.9])
        up = up - (up @ way) * way
        up /= np.linalg.norm(up)
        aside = np.abs(d @ np.cross(way, up))
        half = {"little": 4.0, "thumb": 6.0}.get(name, 4.9)
        on = smooth(0.15, 0.45, n @ up) * (1 - smooth(half - 0.7, half + 0.5, aside)) * (tip < 22)
        nail = np.maximum(nail, on * smooth(0.6, 1.8, back) * (1 - smooth(10.2, 11.6, back)))
        rim = np.maximum(rim, on * smooth(0.2, 1.0, back) * (1 - smooth(1.8, 2.8, back)))
    skin, rosy, dark = np.array([0.265, 0.132, 0.077]), np.array([0.285, 0.098, 0.057]), np.array([0.085, 0.030, 0.016])
    palm = 0.5 - 0.5 * np.clip(n[:, 2] * 1.6, -1, 1)
    colour = skin * (1 - 0.75 * red[:, None]) + rosy * 0.75 * red[:, None]
    colour = colour * (1 + 0.10 * palm[:, None]) + palm[:, None] * np.array([0.015, 0.0, -0.003])
    colour = colour * (1 + 0.07 * mottled[:, None])
    deep = np.clip(fold, 0, 1.8)[:, None] / 1.8
    colour = colour * (1 - 0.8 * deep) + dark * 0.8 * deep
    colour = colour * (1 + 0.12 * np.clip(-fold, 0, 1.6)[:, None])
    colour = colour * (1 - 0.8 * nail[:, None]) + np.array([0.34, 0.185, 0.135]) * 0.8 * nail[:, None]
    colour = colour * (1 - 0.6 * rim[:, None]) + np.array([0.40, 0.31, 0.23]) * 0.6 * rim[:, None]

    scale = 0.1 * SIZE                         # cm
    zero = np.array([wrist[0] + 2.2 / scale, (chains["ring"][0][1] + chains["middle"][0][1]) / 2, chains["middle"][0][2] + 1.0])
    out = [struct.pack("<4sIII", b"HND1", len(p), len(t), len(POSES))]
    out.append(np.clip(colour * 255 / 0.6, 0, 255).round().astype("u1").tobytes())
    out.append(t.astype("<u2").tobytes())
    shapes = {}
    for name, pose in POSES.items():
        q, m = posed(pose)
        q = (q - zero) * scale
        shapes[name] = (q, m)
        out.append((q * 1000).round().astype("<i2").tobytes())            # thousandths of a cm
        out.append((m * 127).round().astype("i1").tobytes())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_bytes(b"".join(out))
    print(f"{len(p)} points, {len(t)} triangles, {len(POSES)} poses, {Path(a.out).stat().st_size / 1024:.0f} KB; cut end at {((p - zero) * scale)[:, 0].min():.1f} cm")
    return shapes, colour, t


if __name__ == "__main__":
    main()
