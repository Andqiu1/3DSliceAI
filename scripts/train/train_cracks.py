"""Train the network that decides where the cracks of a hammer blow go.

    python scripts/train/train_cracks.py --solids runs/marble_split2/model.pt runs/dark_rock_split2/model.pt \
        runs/pine_split2/model.pt --device gpu --out runs/cracks

First it makes examples.  Each one is a random piece of marble, dark rock or
pine, hit at a random point with a random strength.  A share of them
(--slant) are hit at a slant, up to 45 degrees from straight on.  The
toughness of the section comes from the generated materials themselves: the
outside from the 2D texture model, the inside from the 3D solid.  texsynth.blow then simulates
the blow, and texsynth.cracks.trace reads off the cracks that reached the
edge.

Then it trains texsynth.cracks.CrackNet to mark those cracks on a map of the
piece around the blow.  The only loss is the cross-entropy against the
simulated cracks.

At the end it measures the network on blows it never saw, against the
simulation, and next to the rule it replaces: a fixed number of cracks for
each strength of blow, in the directions where the stone is darkest.  It
writes model.pt, examples.npz, log.json and a picture.

A share of the blows (--edge) is a chisel instead: the section runs along the
blow, the point sits on the struck face, and the section is the same along the
chisel's edge.  Cracks that come back to the face there take a chip off and
leave the piece whole; cracks that reach the far side split it.  --init starts
from an earlier network, and --also adds the examples of earlier runs to the
blows simulated here.

Simulating takes most of the time, so --examples takes examples.npz files of
earlier runs instead, several if you like.  The blows held out of each stay
held out.  --compare measures an earlier network on the same blows.
"""
import argparse
import json
import math
import multiprocessing
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from texsynth import checkpoint as shared
from texsynth import cracks as C
from texsynth.blow import simulate_blow
from texsynth.data import load_color
from texsynth.device import pick_device
from texsynth.region import generate_region
from texsynth.solid import load_solid, solid_block
from texsynth.toughness import luminance_range

GRID = 216                       # cells a side of a simulated section
BOX = 288                        # voxels a side of the stored solids
BLOCK = (224, 160, 160)          # voxels of an uncut block
SKIN = 1536                      # pixels a side of the stored outsides
RUBBLE = 0.5                     # a piece with more of it broken than this is crushed, not cracked
SLIVER = 0.025                  # cracks with less sound material than this between them, as a share of the piece, are one crack
MOST = 8                         # cracks kept per blow
CHIP_SLIVER = 0.004              # for a chisel: a chip is a small share of its piece and still a piece
CHISEL = 6.0                     # half the width of a chisel's edge, in voxels: the layers of the section that are read


# ---- examples ---------------------------------------------------------------------------------------

def load_materials(paths, texture_model, boxes, device):
    """How tough the generated materials are: for each, some boxes of the solid and a sheet of the outside."""
    model, codes, seed = shared.load(texture_model, device)
    materials = {}
    for path in paths:
        solid, meta = load_solid(path)
        name = meta["texture"]
        light = luminance_range(load_color(name))
        tough = lambda color: torch.from_numpy(C.softness(color.astype(np.float32) / 255.0, light, name)).half().to(device)
        inside = torch.stack([tough(solid_block(solid, 1000 + k, 1_000_000 * (k + 1), -5000 * k, 777 * k, BOX, BOX, BOX,
                                                tile=96, device=device)[0]) for k in range(boxes)])
        sheet = np.asarray(generate_region(model, seed, 50_000, -80_000, SKIN, SKIN, device=device, code=codes[name].to(device)))
        materials[name] = {"inside": inside, "outside": tough(sheet), "luminance": light}
        print(f"{name}: toughness {float(inside.float().mean()):.2f} inside, {float(materials[name]['outside'].float().mean()):.2f} outside",
              flush=True)
    return materials


def fold(index, size):
    """Reflect any integer index into 0 .. size - 1."""
    index = index.remainder(2 * size - 2)
    return torch.where(index < size, index, 2 * size - 2 - index)


def random_piece(rng):
    """The outline of a section: half-planes (normal, limit) around (0, 0), in voxels."""
    while True:
        turn, whole_block = rng.uniform(0, 2 * math.pi), rng.random() < 0.5
        w, h = rng.uniform(150, 226, 2) if whole_block else rng.uniform(80, 226, 2)
        if math.hypot(w, h) > GRID * C.CELL - 10:
            continue
        ax, ay = np.array([math.cos(turn), math.sin(turn)]), np.array([-math.sin(turn), math.cos(turn)])
        planes = [(ax, w / 2), (-ax, w / 2), (ay, h / 2), (-ay, h / 2)]
        probe = rng.uniform(-1, 1, (800, 2)) @ np.stack([ax * w / 2, ay * h / 2])
        whole = len(probe)
        for _ in range(0 if whole_block else int(rng.integers(0, 4))):                        # sides left by earlier cracks
            a = rng.uniform(0, 2 * math.pi)
            n = np.array([math.cos(a), math.sin(a)])
            limit = float(rng.uniform(-0.3, 0.6)) * min(w, h) / 2
            planes.append((n, limit))
            probe = probe[probe @ n <= limit]
        if len(probe) > 0.2 * whole:
            # Most blows land away from the edge: the deepest of three random points.
            some = probe[rng.integers(0, len(probe), 3 if rng.random() < 0.7 else 1)]
            room = np.min([limit - some @ n for n, limit in planes], 0)
            return planes, C.inset(planes, some[int(room.argmax())])


def within(planes, points):
    ok = np.ones(points.shape[:-1], bool)
    for n, limit in planes:
        ok &= points @ n <= limit
    return ok


def random_slant(rng):
    """A piece of a block and a slanted blow on it: its half-spaces, the blow's direction, two directions
    across it, and the point that is hit."""
    while True:
        whole_block = rng.random() < 0.5
        size = np.array(BLOCK, float) if whole_block else rng.uniform(80, 226, 3)
        rows = [(s * np.eye(3)[a], size[a] / 2) for a in range(3) for s in (-1.0, 1.0)]
        for _ in range(0 if whole_block else int(rng.integers(0, 4))):                        # sides left by earlier cracks
            n = rng.normal(size=3)
            rows.append((n / np.linalg.norm(n), float(rng.uniform(-0.3, 0.6)) * size.min() / 2))
        normal, tilt, a = rows[int(rng.integers(0, len(rows)))][0], math.radians(C.STEEP) * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
        side = np.linalg.svd(normal[None])[2][1:]                                             # two directions along the face that is hit
        down = -math.cos(tilt) * normal + math.sin(tilt) * (math.cos(a) * side[0] + math.sin(a) * side[1])
        e1 = np.linalg.svd(down[None])[2][1]
        e2 = np.cross(down, e1)
        a = rng.uniform(0, 2 * math.pi)
        e1, e2 = math.cos(a) * e1 + math.sin(a) * e2, -math.sin(a) * e1 + math.cos(a) * e2
        probe = rng.uniform(-0.5, 0.5, (1500, 3)) * size
        probe = probe[np.all([probe @ n <= limit for n, limit in rows], 0)]
        if len(probe) < 300:
            continue
        flat = probe @ np.stack([e1, e2], 1)
        planes = C.outline(flat)                                                              # what the hammer sees of the piece
        middle = (flat.min(0) + flat.max(0)) / 2
        if np.abs(flat - middle).max() > GRID * C.CELL / 2 - 6:
            continue
        _, _, through = C.columns(rows, probe, down)
        hit = flat[np.array([n for n, _ in rows])[through] @ down < -math.cos(math.radians(C.STEEP)) + 1e-6]
        if not len(hit):
            continue
        some = hit[rng.integers(0, len(hit), 3 if rng.random() < 0.7 else 1)]
        room = np.min([limit - some @ n for n, limit in planes], 0)
        at = C.inset(planes, some[int(room.argmax())])
        return rows, down, e1, e2, middle, at - middle


def slanted_blow(materials, rng, device):
    """Like ``random_blow``, for a blow that comes in at a slant.  Every place of its section is a line through the piece."""
    name = list(materials)[int(rng.integers(0, len(materials)))]
    stuff = materials[name]
    rows, down, e1, e2, middle, at = random_slant(rng)
    grain = np.array([e1[0], e2[0]]) * (C.FIBRE if name == "pine" else 0.0)
    inside = stuff["inside"][int(rng.integers(0, len(stuff["inside"])))]
    origin, start, turned = rng.uniform(0, BOX, 3), rng.uniform(0, SKIN, (6, 2)), [rng.random() < 0.6 for _ in range(6)]
    seed, energy = int(rng.integers(0, 1 << 31)), math.exp(rng.uniform(math.log(0.4), math.log(2.6)))

    def read(points):
        i = fold(torch.from_numpy(points + origin).to(device).floor().long(), BOX)
        return inside[i[:, 2], i[:, 1], i[:, 0]].double().cpu().numpy()

    def section(points):
        """Toughness of the section, and where there is enough of the piece behind a place."""
        p = (points + middle).reshape(-1, 2) @ np.stack([e1, e2])
        enter, leave, through = C.columns(rows, p, down)
        there = leave - enter > 3.0
        enter, leave = np.where(there, enter, 0.0), np.where(there, leave, 1.0)
        surface = p + enter[:, None] * down
        top = read(surface)
        for k in range(6):                                                                    # faces of the box that show the outside
            on = there & (through == k)
            if turned[k] and on.any():
                i = fold(torch.from_numpy(np.delete(surface[on], k // 2, 1) + start[k]).to(device).floor().long(), SKIN)
                top[on] = stuff["outside"][i[:, 1], i[:, 0]].double().cpu().numpy()
        body = sum(w * read(p + (enter + (k + 0.5) / C.DEPTHS * (leave - enter))[:, None] * down)
                   for k, w in enumerate(C.depth_weights()))
        mixed = np.where(there, 0.5 * top + 0.5 * body, 1.0).reshape(points.shape[:-1])
        return mixed * np.exp(C.DISORDER * C.flaws(seed, points[..., 0], points[..., 1])), there.reshape(points.shape[:-1])

    c = (np.arange(GRID) + 0.5 - GRID / 2) * C.CELL
    tough, solid = section(np.stack(np.meshgrid(c, c), -1))
    ring = section(C.polar_points() + at)
    return {"tough": tough.astype(np.float32), "solid": solid, "at": at, "energy": energy, "grain": grain,
            "x": C.features(*ring, energy, grain / C.FIBRE), "material": name}


def random_edge(rng):
    """A section along a chisel: the outline of the piece under the struck face, as half-planes, and the point."""
    while True:
        turn = rng.uniform(0, 2 * math.pi)
        w, h = rng.uniform(80, 226), rng.uniform(30, 200)                       # along the face, and the depth under it
        if math.hypot(w, h) > GRID * C.CELL - 10:
            continue
        ax, ay = np.array([math.cos(turn), math.sin(turn)]), np.array([-math.sin(turn), math.cos(turn)])
        planes = [(ax, w / 2), (-ax, w / 2), (ay, h / 2)]
        face = (-ay, h / 2)                                                      # the struck face
        for _ in range(int(rng.integers(0, 3))):                                 # sides left by earlier cracks
            a = rng.uniform(0, 2 * math.pi)
            planes.append((np.array([math.cos(a), math.sin(a)]), float(rng.uniform(0.2, 0.8)) * max(w, h) / 2))
        at = -ay * (h / 2) + ax * rng.uniform(-w / 2 + 8, w / 2 - 8) + ay * 2.0  # a little in from the face
        if min(limit - at @ n for n, limit in planes) < 8:
            continue
        return planes + [face], at


def edge_blow(materials, rng, device):
    """A chisel on the face of a piece: like ``random_blow``, with the section along the blow."""
    name = list(materials)[int(rng.integers(0, len(materials)))]
    stuff = materials[name]
    planes, at = random_edge(rng)
    if rng.random() < 0.6:
        frame = np.eye(3)[rng.permutation(3)] * rng.choice([-1.0, 1.0], 3)[:, None]
    else:
        frame = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    a = rng.uniform(0, 2 * math.pi)
    e1, e2 = math.cos(a) * frame[0] + math.sin(a) * frame[1], -math.sin(a) * frame[0] + math.cos(a) * frame[1]
    grain = np.array([e1[0], e2[0]]) * (C.FIBRE if name == "pine" else 0.0)
    inside = stuff["inside"][int(rng.integers(0, len(stuff["inside"])))]
    origin = rng.uniform(0, BOX, 3)
    seed, energy = int(rng.integers(0, 1 << 31)), math.exp(rng.uniform(math.log(0.3), math.log(2.0)))

    def toughness(points):
        p = torch.from_numpy(points.reshape(-1, 2)).to(device).float()
        along = torch.from_numpy(np.stack([e1, e2])).to(device).float()
        edge = torch.from_numpy(frame[2]).to(device).float()
        base = torch.from_numpy(origin).to(device).float() + p @ along

        def read(z):
            i = fold((base + z * edge).floor().long(), BOX)
            return inside[i[:, 2], i[:, 1], i[:, 0]].float()
        body = sum(float(w) * read(-CHISEL + (k + 0.5) / C.DEPTHS * 2 * CHISEL) for k, w in enumerate(C.depth_weights()))
        mixed = (0.5 * read(0.0) + 0.5 * body).double().cpu().numpy().reshape(points.shape[:-1])
        return mixed * np.exp(C.DISORDER * C.flaws(seed, points[..., 0], points[..., 1]))

    c = (np.arange(GRID) + 0.5 - GRID / 2) * C.CELL
    cells = np.stack(np.meshgrid(c, c), -1)
    ring = C.polar_points() + at
    x = C.features(toughness(ring), within(planes, ring), energy, grain / C.FIBRE)
    return {"tough": toughness(cells).astype(np.float32), "solid": within(planes, cells), "at": at, "energy": energy,
            "grain": grain, "x": x, "material": name, "sliver": CHIP_SLIVER}


def random_blow(materials, rng, device):
    """One blow: the toughness and outline on the simulation's grid, and the network's input."""
    name = list(materials)[int(rng.integers(0, len(materials)))]
    stuff = materials[name]
    planes, at = random_piece(rng)
    # The frame of the section inside the material: one of the block's own faces, or any face a cut left.
    if rng.random() < 0.6:
        frame = np.eye(3)[rng.permutation(3)] * rng.choice([-1.0, 1.0], 3)[:, None]
    else:
        frame = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    a = rng.uniform(0, 2 * math.pi)
    e1, e2 = math.cos(a) * frame[0] + math.sin(a) * frame[1], -math.sin(a) * frame[0] + math.cos(a) * frame[1]
    grain = np.array([e1[0], e2[0]]) * (C.FIBRE if name == "pine" else 0.0)
    inside = stuff["inside"][int(rng.integers(0, len(stuff["inside"])))]
    origin, start = rng.uniform(0, BOX, 3), rng.uniform(0, SKIN, 2)
    depth, seed, energy = rng.uniform(40, 226), int(rng.integers(0, 1 << 31)), math.exp(rng.uniform(math.log(0.4), math.log(2.6)))
    cut_face = rng.random() < 0.4                                       # hit on a face that shows the inside

    def toughness(points):
        p = torch.from_numpy(points.reshape(-1, 2)).to(device).float()
        along = torch.from_numpy(np.stack([e1, e2])).to(device).float()
        down = torch.from_numpy(frame[2]).to(device).float()
        base = torch.from_numpy(origin).to(device).float() + p @ along

        def read(z):
            i = fold((base + z * down).floor().long(), BOX)
            return inside[i[:, 2], i[:, 1], i[:, 0]].float()
        weights = C.depth_weights()
        body = sum(float(w) * read((k + 0.5) / C.DEPTHS * depth) for k, w in enumerate(weights))
        if cut_face:
            top = read(0.0)
        else:
            i = fold((torch.from_numpy(start).to(device).float() + p).floor().long(), SKIN)
            top = stuff["outside"][i[:, 1], i[:, 0]].float()
        mixed = (0.5 * top + 0.5 * body).double().cpu().numpy().reshape(points.shape[:-1])
        return mixed * np.exp(C.DISORDER * C.flaws(seed, points[..., 0], points[..., 1]))

    c = (np.arange(GRID) + 0.5 - GRID / 2) * C.CELL
    cells = np.stack(np.meshgrid(c, c), -1)
    ring = C.polar_points() + at
    x = C.features(toughness(ring), within(planes, ring), energy, grain / C.FIBRE)
    return {"tough": toughness(cells).astype(np.float32), "solid": within(planes, cells), "at": at, "energy": energy,
            "grain": grain, "x": x, "material": name}


def read_cracks(job):
    """The cracks of one simulated blow that reach the edge, as columns at every ring, padded with nan."""
    damage, at, area, sliver = job
    grid = len(damage)
    points = (C.polar_points(4) + at) / C.CELL + grid / 2 - 0.5
    x, y = points[..., 0].clip(0, grid - 1.001), points[..., 1].clip(0, grid - 1.001)
    i, j = x.astype(int), y.astype(int)
    fx, fy = x - i, y - j
    value = ((damage[j, i] * (1 - fx) + damage[j, i + 1] * fx) * (1 - fy)
             + (damage[j + 1, i] * (1 - fx) + damage[j + 1, i + 1] * fx) * fy)
    value = value.reshape(C.RINGS, 4, C.ANGLES, 4)
    sound = (value < 0.5).mean((1, 3)) * area * C.weight()                    # voxels of sound material
    value = value.max((1, 3))
    found = []
    for path in C.trace(value, area, likely=0.75, most=MOST):
        on = value[np.arange(len(path)), np.round(path).astype(int) % C.ANGLES]
        if len(path) > 3 and on[2:].min() > 0.4:
            found.append(path)
    # Where the stone is crushed many paths reach the edge side by side.  Between two cracks there has to be a piece.
    found = C.thin(found, sound, sliver * (area * C.weight()).sum())
    paths = np.full((MOST, C.RINGS), np.nan, np.float32)
    for n, path in enumerate(found):
        paths[n, :len(path)] = path
    return paths


def make_examples(materials, count, batch, slant, rng, device, pool, edge=0.0):
    out = {"x": [], "paths": [], "energy": [], "material": [], "grain": []}
    shown, start = [], time.time()
    for done in range(0, count, batch):
        kinds = [edge_blow if rng.random() < edge else slanted_blow if rng.random() < slant else random_blow
                 for _ in range(min(batch, count - done))]
        blows = [kind(materials, rng, device) for kind in kinds]
        stack = lambda key: torch.from_numpy(np.stack([b[key] for b in blows])).to(device)
        damage = simulate_blow(stack("tough"), stack("solid"), (stack("at") / C.CELL + GRID / 2).float(),
                               C.PRESSURE * stack("energy").sqrt().float(), stack("grain").float()).cpu().numpy()
        # A blow far too strong for its piece crushes it.  There are no cracks to read off then, so it is left out.
        crushed = [float(d[b["solid"]].mean()) > RUBBLE for d, b in zip(damage, blows)]
        blows, damage = [b for b, c in zip(blows, crushed) if not c], [d for d, c in zip(damage, crushed) if not c]
        out["paths"] += pool.map(read_cracks, [(d, b["at"], b["x"][1], b.get("sliver", SLIVER)) for d, b in zip(damage, blows)],
                                 chunksize=4)
        for key in ("x", "energy", "material", "grain"):
            out[key] += [b[key] for b in blows]
        if len(shown) < 64:
            shown += [dict(b, damage=d) for b, d in zip(blows, damage)][:64 - len(shown)]
        found = np.mean([np.isfinite(p[:, 0]).sum() for p in out["paths"]])
        print(f"{len(out['x'])} blows, {time.time() - start:.0f} s, {found:.2f} cracks each", flush=True)
    return {k: np.stack(v) for k, v in out.items()}, shown


# ---- training ---------------------------------------------------------------------------------------

def target_map(paths, device):
    """(B, MOST, RINGS) columns -> the map the network should draw, (B, RINGS, ANGLES)."""
    column = torch.arange(C.ANGLES, device=device).view(1, 1, 1, -1)
    gap = (column - paths.nan_to_num(1e6)[..., None] + C.ANGLES / 2).remainder(C.ANGLES) - C.ANGLES / 2
    line = torch.exp(-0.5 * gap ** 2) * torch.isfinite(paths)[..., None]
    return line.amax(1)


def turned(x, paths, rng):
    """The same blow on a piece that is turned, and half the time mirrored."""
    shift = int(rng.integers(0, C.ANGLES))
    x, paths = x.roll(shift, 3), paths + shift
    if rng.random() < 0.5:
        x, paths = x.flip(3).clone(), C.ANGLES - 1 - paths
        x[:, 5] = -x[:, 5]
    return x, paths


# ---- measuring --------------------------------------------------------------------------------------

def darkest(x, energy, rng):
    """The rule the network replaces: 2, 3 or 4 straight cracks where the piece is weakest, 50 degrees apart."""
    area = x[1]
    score = (x[0] * area).sum(0) / np.maximum(area.sum(0), 1e-6)
    score = (score - score.mean()) / (score.std() + 1e-9) + 1.2 * rng.random(C.ANGLES)
    if (x[4:] ** 2).sum() > 0.1 * C.RINGS * C.ANGLES:                    # wood splits along its fibres
        a = int(np.argmax(x[4][0]))
        picks = [a, (a + C.ANGLES // 2) % C.ANGLES]
    else:
        picks = []
        for a in np.argsort(score):
            if all(abs((a - b + C.ANGLES / 2) % C.ANGLES - C.ANGLES / 2) >= 50 / 360 * C.ANGLES for b in picks):
                picks.append(int(a))
            if len(picks) == (2 if energy < 0.8 else 3 if energy < 1.4 else 4):
                break
    return [np.full(max(1, int((area[:, a] >= 0.5).sum())), float(a)) for a in picks]


def compare(guess, truth):
    """Pairs of guessed and true cracks, closest first, and how far apart each pair runs in degrees."""
    gap = np.full((len(guess), len(truth)), 1e9)
    for i, a in enumerate(guess):
        for j, b in enumerate(truth):
            n = min(len(a), len(b))
            d = (a[:n] - b[:n] + C.ANGLES / 2) % C.ANGLES - C.ANGLES / 2
            gap[i, j] = np.abs(d).mean() * 360 / C.ANGLES
    pairs = []
    while gap.size and gap.min() < 1e8:
        i, j = np.unravel_index(gap.argmin(), gap.shape)
        pairs.append(float(gap[i, j]))
        gap[i], gap[:, j] = 1e9, 1e9
    return pairs


def measure(predict, data, near=15.0):
    hits = guessed = real = right = held = 0
    gaps = []
    for k in range(len(data["x"])):
        truth = [p[np.isfinite(p)] for p in data["paths"][k] if np.isfinite(p[0])]
        guess = predict(k)
        pairs = compare(guess, truth)
        gaps += pairs
        hits += sum(g <= near for g in pairs)
        guessed, real, right = guessed + len(guess), real + len(truth), right + (len(guess) == len(truth))
        held += (len(guess) >= 2) == (len(truth) >= 2)
    n = len(data["x"])
    return {"cracks_found": hits / max(1, real), "cracks_that_are_real": hits / max(1, guessed), "count_right": right / n,
            "breaks_or_holds_right": held / n, "mean_count": guessed / n, "true_count": real / n,
            "median_gap_degrees": float(np.median(gaps)) if gaps else None}


def picture(shown, data, net, likely, path, count=8):
    """Per blow: the simulation with its cracks read off (blue) and the network's (red)."""
    tiles = []
    for k in [k for k in range(min(len(shown), len(data["paths"]))) if np.isfinite(data["paths"][k][:, 0]).sum() >= 2][:count]:
        b = shown[k]
        grey = (1 - 0.85 * b["damage"]) * np.where(b["solid"], 0.35 + 0.6 * b["tough"] / b["tough"].max(), 1.0)
        a = np.repeat((grey.clip(0, 1) * 255).astype(np.uint8)[..., None], 3, 2).repeat(3, 0).repeat(3, 1)
        plain = np.repeat((np.where(b["solid"], 0.35 + 0.6 * b["tough"] / b["tough"].max(), 1.0).clip(0, 1) * 255).astype(np.uint8)[..., None], 3, 2).repeat(3, 0).repeat(3, 1)
        with torch.no_grad():
            chance = torch.sigmoid(net(torch.from_numpy(b["x"])[None].to(next(net.parameters()).device)))[0].cpu().numpy()
        for im, paths, ink in ((a, [p[np.isfinite(p)] for p in data["paths"][k] if np.isfinite(p[0])], (30, 90, 230)),
                               (plain, C.read(chance, b["x"][1], likely), (220, 40, 30))):
            for p in paths:
                r, t = C.rings()[:len(p)], p * C.TURN
                fine = np.linspace(0, len(p) - 1, 800)
                px = np.interp(fine, np.arange(len(p)), r * np.cos(t)) + b["at"][0]
                py = np.interp(fine, np.arange(len(p)), r * np.sin(t)) + b["at"][1]
                i, j = [((v / C.CELL + len(b["tough"]) / 2) * 3).astype(int).clip(1, 3 * len(b["tough"]) - 2) for v in (px, py)]
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        im[j + dy, i + dx] = ink
        tiles.append(np.asarray(Image.fromarray(np.concatenate([a, plain], 0)).resize((576, 1152))))
    if tiles:
        Image.fromarray(np.concatenate(tiles, 1)).save(path)


def main():
    ap = argparse.ArgumentParser(description="Train the network that decides where the cracks of a blow go.")
    ap.add_argument("--solids", nargs="+", help="checkpoints of the 3D solids (scripts/train/train_solid.py); not needed with --examples")
    ap.add_argument("--texture-model", default=os.path.join(ROOT, "models", "shared_7tex", "model.pt"))
    ap.add_argument("--blows", type=int, default=4096)
    ap.add_argument("--held-out", type=int, default=384)
    ap.add_argument("--boxes", type=int, default=6, help="boxes of the solid per material")
    ap.add_argument("--sim-batch", type=int, default=128)
    ap.add_argument("--slant", type=float, default=0.4, help="share of the blows that come in at a slant")
    ap.add_argument("--edge", type=float, default=0.0, help="share of the blows that are a chisel on the edge of a section")
    ap.add_argument("--examples", nargs="+", help="examples.npz files to use instead of simulating")
    ap.add_argument("--also", nargs="+", default=[], help="examples.npz files of earlier runs to use as well as the new blows")
    ap.add_argument("--init", help="a trained crack network to start from")
    ap.add_argument("--compare", help="a trained crack network to measure on the same blows")
    ap.add_argument("--widths", type=int, nargs=3, default=(32, 64, 96))
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--decay", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--noise", type=float, default=0.03, help="noise on the toughness the network reads while training")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "cracks"))
    a = ap.parse_args()
    if not a.examples and not a.solids:
        ap.error("give --solids to simulate blows, or --examples to use blows already simulated")
    # The workers start before anything touches the GPU, and only when there are blows to simulate.
    pool = None if a.examples else multiprocessing.get_context("fork" if os.name == "posix" else "spawn").Pool(min(16, os.cpu_count() or 1))
    device = pick_device(a.device)
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    files = a.examples or [os.path.join(a.out, "examples.npz")]
    if not a.examples:
        materials = load_materials(a.solids, a.texture_model, a.boxes, device)
        luminance = {name: m["luminance"] for name, m in materials.items()}
        data, shown = make_examples(materials, 2 * a.held_out + a.blows, a.sim_batch, a.slant, rng, device, pool, a.edge)
        np.savez(files[0], shown=np.array(shown, dtype=object), luminance=np.array(luminance, dtype=object), **data)
        pool.close()
    files += [f for f in a.also if f not in files]
    # The first blows of a file are for the final measurement only.  The next few decide when to stop training.
    tests, stops, trains, shown, luminance = [], [], [], [], {}
    for path in files:
        kept = np.load(path, allow_pickle=True)
        data = {k: kept[k] for k in ("x", "paths", "energy", "material", "grain")}
        luminance.update(kept["luminance"].item())            # the materials of every file, not of the last one alone
        for part, s in ((tests, slice(0, a.held_out)), (stops, slice(a.held_out, 2 * a.held_out)), (trains, slice(2 * a.held_out, None))):
            part.append({k: v[s] for k, v in data.items()})
        shown.append(list(kept["shown"]))
    test, stop, train = [{k: np.concatenate([p[k] for p in part]) for k in part[0]} for part in (tests, stops, trains)]
    xs, ps = torch.from_numpy(train["x"]).to(device), torch.from_numpy(train["paths"]).to(device)

    net = C.CrackNet(a.widths, a.dropout).to(device)
    if a.init:
        start_from = torch.load(a.init, map_location="cpu", weights_only=False)
        net.load_state_dict(start_from["state"])
        print(f"starting from {a.init} (step {start_from.get('step')})", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.decay)
    tx = torch.from_numpy(test["x"]).to(device)
    vx, vp = torch.from_numpy(stop["x"]).to(device), torch.from_numpy(stop["paths"]).to(device)

    def loss_of(x, paths):
        inside = (x[:, 1] >= 0.5).float()
        each = F.binary_cross_entropy_with_logits(net(x), target_map(paths, device), reduction="none")
        return (each * inside).sum() / inside.sum()

    print(f"network: {net.n_params():,} parameters, {len(xs)} blows to learn from, {len(tx)} held out", flush=True)
    log, start, best = [], time.time(), None
    for step in range(1, a.steps + 1):
        for group in opt.param_groups:
            group["lr"] = a.lr * min(1.0, step / 200) * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * step / a.steps)))
        pick = torch.from_numpy(rng.integers(0, len(xs), a.batch)).to(device)
        x, paths = turned(xs[pick], ps[pick], rng)
        x[:, 0] += a.noise * torch.randn_like(x[:, 0]) * (x[:, 1] > 0)
        net.train()
        loss = loss_of(x, paths)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == a.steps:
            net.eval()
            with torch.no_grad():
                held = float(loss_of(vx, vp))
            log.append({"step": step, "loss": loss.item(), "held_out_loss": held, "seconds": time.time() - start})
            print(json.dumps(log[-1]), flush=True)
            if best is None or held < best[0]:
                best = (held, step, {k: v.clone() for k, v in net.state_dict().items()})

    net.load_state_dict(best[2])
    net.eval()
    print(f"keeping step {best[1]}", flush=True)
    with torch.no_grad():
        chance = torch.sigmoid(net(tx)).cpu().numpy()
        some = np.linspace(0, len(vx) - 1, 256 * len(files)).astype(int)
        seen = torch.sigmoid(net(vx[torch.from_numpy(some).to(device)])).cpu().numpy()
    # How sure a path has to be is set on the blows that stopped the training, so that the number of cracks comes out right.
    real = float(np.isfinite(stop["paths"][some][:, :, 0]).sum())
    levels = np.linspace(0.02, 0.5, 25)
    counts = [sum(len(C.read(seen[k], stop["x"][some[k]][1], level)) for k in range(len(seen))) for level in levels]
    likely = float(levels[int(np.argmin([abs(c - real) for c in counts]))])
    summary = {"likely": likely, "network": measure(lambda k: C.read(chance[k], test["x"][k][1], likely), test),
               "darkest_direction_rule": measure(lambda k: darkest(test["x"][k], test["energy"][k], np.random.default_rng(k)), test)}
    for name in luminance:
        rows = np.flatnonzero(test["material"] == name)
        if not len(rows):                                   # a small held-out set may have none of one material
            continue
        part = {k: v[rows] for k, v in test.items()}
        summary[name] = measure(lambda k: C.read(chance[rows[k]], part["x"][k][1], likely), part)
    earlier = C.Cracks.load(a.compare) if a.compare else None
    for path, part in zip(files, tests):                      # every file on its own, and an earlier network next to it
        here = C.Cracks(net.cpu(), {"likely": likely})
        summary[path] = {"network": measure(lambda k: here.predict(part["x"][k]), part)}
        if earlier:
            summary[path]["compare"] = measure(lambda k: earlier.predict(part["x"][k]), part)
    print("held out:", json.dumps(summary, indent=1), flush=True)
    torch.save({"kind": "cracks", "cfg": net.config(), "state": {k: v.cpu() for k, v in net.state_dict().items()},
                "likely": likely, "luminance": luminance, "step": best[1], "params": net.n_params(), "blows": len(xs),
                "held_out": summary}, os.path.join(a.out, "model.pt"))
    with open(os.path.join(a.out, "log.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "log": log}, fh, indent=1)
    for number, (few, part) in enumerate(zip(shown, tests)):   # the pictures last: the network is already saved
        picture(few, {k: v[:64] for k, v in part.items()}, net, likely, os.path.join(a.out, f"samples{number or ''}.png"))


if __name__ == "__main__":
    main()
