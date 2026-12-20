"""Simulate how each material breaks, and save the break as a new map aligned with its photo.

    python scripts/make_fracture_maps.py --materials marble dark_rock pine --device gpu

The photographed height map shows a weathered surface (or, for the pine, a
flat coated board).  It says nothing about what a fresh break looks like, so
this script computes one with the fracture model in texsynth.fracture: the
break is the surface of least energy through a slab of the material lying
under the photographed face.  The slab's toughness is built from the real
maps plus hashed noise for what the photo cannot show:

  stone  Rock is made of grains, and it is weakest where grains meet, so the
         slab is filled with hashed grains at two sizes whose boundaries are
         weak.  The low parts of a weathered face are where the rock was
         weakest, so toughness also rises with the photographed height, and
         that pattern is carried straight down into the slab.  The break runs
         between grains and steps along the weak seams, which gives facets.
  wood   Fibres run along x, in bundles whose boundaries are weak.  Parting
         fibres is cheap and cutting across them costs several times more, so
         the break stays level along the grain and steps between bundles.
         Dark late wood is tougher than pale early wood.

For wood it also makes an end-grain exemplar, because there is no photo of
one: growth rings at 45 degrees to the board's faces (a rift-sawn board, the
one cut whose two long faces both show straight grain), colored by reading
the real photo across its grain.  Its break is computed with the fibres
running into the slab, which gives splinters.

Writes assets/fracture/<material>_frac.png (16-bit), for wood also
<material>_end_diff.png and <material>_end_frac.png, an index.json with the
depth each map spans, and lit previews under outputs/fracture/.
These maps are simulated, not photographed.
"""
import argparse
import json
import math
import os
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from texsynth.data import load_color_and_height
from texsynth.device import pick_device
from texsynth.fracture import break_field, surface_height
from texsynth.normals import normals_from_height
from texsynth.solid import noise_volume

KINDS = {"marble": "stone", "dark_rock": "stone", "soil": "stone", "trail": "stone", "desert_sand": "stone",
         "carved_layer_stack": "stone", "pine": "wood", "osb": "wood"}
NOISE_LEVEL = 2000               # hashed-noise levels used here, clear of the generators'
ACROSS_FIBRES = 8.0              # cutting across wood fibres costs this many times more than parting them
ALONG_GRAIN_STEP = 16            # the wood solve uses voxels this many pixels long along the grain
RING_ANGLE = math.radians(45.0)  # rift-sawn: rings at 45 degrees to the faces


def smooth_noise(seed, level, shape, spacing):
    """Smooth hashed noise in about [-1, 1], (D, H, W), on a lattice of `spacing` = (z, y, x) voxels.

    It wraps around in x and y, like the materials, so the simulated maps tile too."""
    depth, height, width = shape
    sz, sy, sx = spacing
    d, h, w = -(-depth // sz), height // sy, width // sx
    if h * sy != height or w * sx != width:
        raise ValueError("the x and y spacing must divide the map size")
    lattice = noise_volume(seed, 0, 0, 0, w, h, d + 1, 1, level)[0]
    lattice = torch.cat([lattice, lattice[:, :1]], 1)
    lattice = torch.cat([lattice, lattice[:, :, :1]], 2)                # wrap in y and x
    full = F.interpolate(lattice[None, None], size=(d * sz + 1, h * sy + 1, w * sx + 1), mode="trilinear",
                         align_corners=True)[0, 0]
    return full[:depth, :height, :width] / math.sqrt(3.0)


def grains(seed, level, shape, spacing, device, chunk=8):
    """How far each voxel is from the nearest grain boundary, (D, H, W) on `device`: 0 on a boundary.

    Grains are the cells around hashed points, one per lattice cell of `spacing` = (z, y, x) voxels
    (Worley noise).  The value is the gap between the distances to the nearest and second nearest
    point, in units of the cell size.  Uneven spacing gives long grains, such as fibre bundles.
    The grains wrap around in x and y."""
    depth, height, width = shape
    sz, sy, sx = spacing
    nz, ny, nx = -(-depth // sz) + 2, height // sy, width // sx
    if ny * sy != height or nx * sx != width:
        raise ValueError("the x and y grain size must divide the map size")
    jitter = (noise_volume(seed, 0, 0, 0, nx, ny, nz, 3, level) / (2.0 * math.sqrt(3.0)) + 0.5).to(device)
    py = (torch.arange(height, device=device) + 0.5) / sy
    px = (torch.arange(width, device=device) + 0.5) / sx
    cy, cx = py.floor().long(), px.floor().long()
    out = torch.empty(shape, device=device)
    for z0 in range(0, depth, chunk):
        pz = (torch.arange(z0, min(z0 + chunk, depth), device=device) + 0.5) / sz + 1.0   # one spare cell below
        cz = pz.floor().long()
        nearest = torch.full((len(pz), height, width), 1e9, device=device)
        second = nearest.clone()
        for oz in (-1, 0, 1):
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    iz, iy, ix = cz + oz, (cy + oy) % ny, (cx + ox) % nx
                    point = jitter[:, iz][:, :, iy][:, :, :, ix]                         # (3, d, H, W)
                    gap = (point[2] + (cz + oz).view(-1, 1, 1) - pz.view(-1, 1, 1)) ** 2
                    gap = gap + (point[1] + (cy + oy).view(1, -1, 1) - py.view(1, -1, 1)) ** 2
                    gap = gap + (point[0] + (cx + ox).view(1, 1, -1) - px.view(1, 1, -1)) ** 2
                    second = torch.minimum(second, torch.maximum(nearest, gap))
                    nearest = torch.minimum(nearest, gap)
        out[z0:z0 + len(pz)] = second.sqrt() - nearest.sqrt()
    return out


def boundaries(distance, width, floor):
    """Toughness factor from `grains`: `floor` on a grain boundary, rising to 1 over `width` cell sizes."""
    return floor + (1.0 - floor) * smoothstep(distance, 0.0, width)


def heterogeneity(seed, level, shape, spacings):
    """Sum of smooth noise at several scales, scaled to unit variance."""
    total = sum(smooth_noise(seed, level + k, shape, spacing) for k, spacing in enumerate(spacings))
    return total / total.std()


def smoothstep(x, low, high):
    t = ((x - low) / (high - low)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def blur(image, radius):
    """Box blur of (H, W) that wraps around, applied twice."""
    size = 2 * radius + 1
    padded = F.pad(image[None, None], (2 * radius,) * 4, mode="circular")
    return F.avg_pool2d(F.avg_pool2d(padded, size, stride=1), size, stride=1)[0, 0]


def darkness(color):
    """How dark each pixel is against the material's own range, (H, W) in [0, 1]."""
    luminance = (color * torch.tensor([0.299, 0.587, 0.114]).view(3, 1, 1)).sum(0)
    low, high = torch.quantile(luminance.flatten()[::7], torch.tensor([0.02, 0.98]))
    return 1.0 - ((luminance - low) / (high - low)).clamp(0.0, 1.0)


def stone_slab(color, weathered, seed, depth, disorder, device):
    """Toughness (D, H, W) under a weathered stone face, and the cost of each crack direction."""
    shape = (depth,) + weathered.shape
    seams = (0.35 + 0.65 * smoothstep(blur(weathered, 1), 0.15, 0.6)).to(device)   # low, worn-out seams are weak
    slabs = boundaries(grains(seed, NOISE_LEVEL + 1, shape, (64, 64, 64), device), 0.06, 0.4)
    blocks = boundaries(grains(seed, NOISE_LEVEL + 2, shape, (32, 32, 32), device), 0.12, 0.3)
    crystals = boundaries(grains(seed, NOISE_LEVEL + 3, shape, (8, 8, 8), device), 0.3, 0.5)
    flaws = heterogeneity(seed, NOISE_LEVEL + 4, shape, [(s, s, s) for s in (4, 16, 64)]).to(device)
    return seams[None] * slabs * blocks * crystals * torch.exp(disorder * flaws), (1.0, 1.0, 1.0), 1


def wood_slab(color, weathered, seed, depth, disorder, device):
    """Toughness under a board's face with fibres along x, on voxels ALONG_GRAIN_STEP pixels long.

    The break changes slowly along the grain, so long voxels lose little, and they make the cost of
    a step the same order in every grid direction, which the solver needs to settle."""
    shape = (depth,) + weathered.shape
    late_wood = (0.6 + 0.8 * blur(darkness(color), 1)).to(device)
    bundles = boundaries(grains(seed, NOISE_LEVEL + 11, shape, (8, 8, 512), device), 0.25, 0.3)
    fibres = boundaries(grains(seed, NOISE_LEVEL + 12, shape, (4, 4, 256), device), 0.3, 0.5)
    flaws = heterogeneity(seed, NOISE_LEVEL + 13, shape, [(4, 4, 128), (16, 16, 512)]).to(device)
    toughness = late_wood[None] * bundles * fibres * torch.exp(disorder * flaws)
    long_voxels = F.avg_pool3d(toughness[None, None], (1, 1, ALONG_GRAIN_STEP))[0, 0]
    return long_voxels, (ACROSS_FIBRES / ALONG_GRAIN_STEP, 1.0, 1.0), ALONG_GRAIN_STEP


def end_grain_color(color, seed):
    """An end-grain exemplar (3, H, W) built from the board's photo: rows are y, columns are z.

    A ring is a surface of constant distance from the tree's center.  On a rift-sawn board the
    rings cross the end at 45 degrees and curve slightly.  Each pixel takes the photo's color at
    the cross-grain position of its ring, so ring spacing and colors come from the real wood, and
    the long faces and the end describe one consistent set of rings."""
    _, height, width = color.shape
    yy, zz = torch.meshgrid(torch.arange(height, dtype=torch.float64), torch.arange(width, dtype=torch.float64),
                            indexing="ij")
    center = 6.0 * height                                               # the pith is far outside the board
    cy, cz = -center * math.sin(RING_ANGLE), -center * math.cos(RING_ANGLE)
    radius = torch.sqrt((yy - cy) ** 2 + (zz - cz) ** 2) - center       # about (y + z) / sqrt(2)
    along = (zz * math.sin(RING_ANGLE) - yy * math.cos(RING_ANGLE))     # position along a ring
    wobble = smooth_noise(seed, NOISE_LEVEL + 20, (1, height, width), (1, 128, 128))[0].double()
    # A face shows the rings spaced 1 / sin(45) wider than they are, so read the photo that much faster.
    row = (radius + 6.0 * wobble) / math.sin(RING_ANGLE)
    column = along * 0.03 + 40.0 * wobble                               # the photo changes slowly along a ring
    grid = torch.stack([(column / width % 1.0) * 2.0 - 1.0, (row / height % 1.0) * 2.0 - 1.0], -1).float()
    # Average the photo along the grain first: on the end, a ring is a band, not a set of fibre streaks.
    banded = F.avg_pool2d(F.pad(color[None], (48, 48, 0, 0), mode="circular"), (1, 97), stride=1)[0]
    wrapped = F.pad(banded[None], (1, 1, 1, 1), mode="circular")        # so reads wrap around the photo
    grid = grid * torch.tensor([width / (width + 2.0), height / (height + 2.0)])
    rings = F.grid_sample(wrapped, grid[None], mode="bilinear", padding_mode="border", align_corners=False)[0]
    pores = smooth_noise(seed, NOISE_LEVEL + 21, (1, height, width), (1, 2, 2))[0]
    return (rings * (1.0 + 0.06 * pores)).clamp(0.0, 1.0)


def end_grain_slab(color, seed, depth, disorder, device):
    """Toughness (D, H, W) behind an end-grain face: the fibres run into the slab.

    Each fibre bundle snaps at its own weakest point, so the weak points are small in every
    direction while the boundaries between bundles run the full depth."""
    shape = (depth,) + color.shape[1:]
    late_wood = (0.6 + 0.8 * blur(darkness(color), 1)).to(device)
    bundles = boundaries(grains(seed, NOISE_LEVEL + 31, shape, (4 * depth, 8, 8), device), 0.25, 0.3)
    flaws = heterogeneity(seed, NOISE_LEVEL + 32, shape, [(4, 8, 8), (8, 16, 16), (16, 32, 32)]).to(device)
    return late_wood[None] * bundles * torch.exp(2.0 * disorder * flaws), (1.0, 1.0, ACROSS_FIBRES), 1


def simulate(slab, anisotropy, long_x, iterations):
    """Break the slab; return the height in voxels on the CPU, how settled the solution is, and the seconds.

    `long_x` is how many pixels each voxel spans along x; the height is stretched back to pixels.
    One-voxel stair steps on sloping facets are smoothed with a blur one pixel wide."""
    start = time.time()
    field = break_field(slab, anisotropy, iterations)
    decided = float(((field < 0.05) | (field > 0.95)).float().mean())   # 1.0 = a crisp surface everywhere
    height = surface_height(field).cpu()
    if long_x > 1:
        wrapped = torch.cat([height, height[:, :1]], 1)[None, None]     # one more column, so the stretch wraps
        size = (height.shape[0], height.shape[1] * long_x + 1)
        height = F.interpolate(wrapped, size=size, mode="bilinear", align_corners=True)[0, 0, :, :-1]
    return blur(height, 1), decided, time.time() - start


def span(height):
    """Depth in voxels between the 1% and 99% levels of a break."""
    low, high = torch.quantile(height.flatten()[::5], torch.tensor([0.01, 0.99]))
    return float(high - low)


def save_map(height, voxels, path):
    """Save a height in voxels at 16 bits, with `voxels` of depth spanning 0..1 around its median."""
    unit = ((height - height.median()) / voxels + 0.5).clamp(0.0, 1.0)
    Image.fromarray((unit.numpy() * 65535.0 + 0.5).astype(np.uint16)).save(path)
    return unit


def lit_preview(color, unit, voxels, path, size=512):
    """Color shaded by the break's relief, beside the relief itself."""
    normal = normals_from_height(unit, voxels)
    light = F.normalize(torch.tensor([-0.5, 0.6, 0.62]), dim=0).view(3, 1, 1)
    shade = (normal * light).sum(0).clamp(0.0, 1.0)
    lit = (color[:, 1:-1, 1:-1] * (0.3 + 0.95 * shade)).clamp(0.0, 1.0)
    sheet = torch.cat([lit[:, :size, :size], unit[None, 1:-1, 1:-1].expand(3, -1, -1)[:, :size, :size]], 2)
    Image.fromarray((sheet.permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser(description="Simulate each material's break surface as a map aligned with its photo.")
    ap.add_argument("--materials", nargs="+", default=["marble", "dark_rock", "pine"])
    ap.add_argument("--depth", type=int, default=64, help="thickness of the simulated slab in voxels")
    ap.add_argument("--disorder", type=float, default=0.6, help="strength of the hashed toughness variation")
    ap.add_argument("--iterations", type=int, nargs="+", default=(2400, 1200, 600),
                    help="solver steps per level, coarsest first")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="auto",
                    help="auto (GPU if there is one), cpu, gpu, or a torch device name such as cuda:1")
    ap.add_argument("--out", default=os.path.join(ROOT, "assets", "fracture"))
    ap.add_argument("--previews", default=os.path.join(ROOT, "outputs", "fracture"))
    a = ap.parse_args()
    device = pick_device(a.device)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.previews, exist_ok=True)
    index_path = os.path.join(a.out, "index.json")
    index = json.load(open(index_path, encoding="utf-8")) if os.path.exists(index_path) else {}
    settings = {"depth": a.depth, "disorder": a.disorder, "iterations": list(a.iterations), "seed": a.seed}

    for material in a.materials:
        kind = KINDS.get(material, "stone")
        stack, _ = load_color_and_height(material)
        color, weathered = stack[:3], stack[3]
        build = wood_slab if kind == "wood" else stone_slab
        seed = a.seed ^ zlib.crc32(material.encode())      # each material has its own grains
        slab, anisotropy, long_x = build(color, weathered, seed, a.depth, a.disorder, device)
        height, decided, seconds = simulate(slab, anisotropy, long_x, a.iterations)
        del slab
        print(f"{material} ({kind}): break spans {span(height):.1f} voxels (1% to 99%), rms {height.std():.2f}, "
              f"decided {decided:.0%}, {seconds:.0f} s on {device}", flush=True)
        faces = {material: (color, height)}
        if kind == "wood":           # the end of the board: no photo exists, so build one and break it too
            end = end_grain_color(color, seed)
            Image.fromarray((end.permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)).save(
                os.path.join(a.out, f"{material}_end_diff.png"))
            slab, anisotropy, long_x = end_grain_slab(end, seed, a.depth // 4, a.disorder, device)
            end_height, decided, seconds = simulate(slab, anisotropy, long_x, a.iterations)
            del slab
            print(f"{material} end grain: break spans {span(end_height):.1f} voxels, rms {end_height.std():.2f}, "
                  f"decided {decided:.0%}, {seconds:.0f} s", flush=True)
            faces[f"{material}_end"] = (end, end_height)
        # One scale for all faces of a material, so a height value means the same depth on each.
        voxels = max(span(face_height) for _, face_height in faces.values())
        for name, (face_color, face_height) in faces.items():
            unit = save_map(face_height, voxels, os.path.join(a.out, f"{name}_frac.png"))
            lit_preview(face_color, unit, voxels, os.path.join(a.previews, f"{name}.png"))
            index[name] = {"kind": kind, "voxels_per_unit": round(voxels, 2), "span_voxels": round(span(face_height), 2),
                           **settings}

    with open(index_path, "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=1, sort_keys=True)
    print("wrote", index_path)


if __name__ == "__main__":
    main()
