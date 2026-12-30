"""Turn a statue's mesh into the shape the Unreal sim can start from in place of the whole block.

The sim's block is a box of voxels.  A statue is that same stone with a shape cut out of it: for every voxel of a
grid around the statue this writes how deep inside the statue it is, in voxels (negative outside).  The plugin
reads the file, stands the grid in the middle of the block's floor, and treats "inside the statue" as one more
test a point of a piece has to pass.  The stone's colour still comes from the block, so the statue is made of
the block's own marble and breaks like it.

    python scripts/art/make_statue_shape.py --out <project>/SliceData/statue/statue.shape

The mesh is `assets/statue/marble_bust_01` (Poly Haven, CC0).  Only its shape is used, not its textures.

File: the bytes "SSH1", three int32 (the grid's size along x, y and z), one float32 (voxels per count), then one
int8 per voxel, x fastest, then y from the top down, then z, as the block's own voxels are laid out.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MESH = ROOT / "assets" / "statue" / "marble_bust_01" / "marble_bust_01_1k.gltf"
REACH = 6          # distances are kept up to this many voxels from the surface
TYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def load_gltf(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """The triangles of a .gltf with its buffers beside it: points (N, 3), x right, y up, z to the front, and
    corners (M, 3).  Each node's own move, turn and scale are applied; nodes inside nodes are not followed."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    buffers = [(path.parent / b["uri"]).read_bytes() for b in doc["buffers"]]

    def read(index: int) -> np.ndarray:
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        kind, width = np.dtype(TYPES[acc["componentType"]]), WIDTH[acc["type"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = view.get("byteStride") or kind.itemsize * width
        raw = np.frombuffer(buffers[view["buffer"]], np.uint8, count=stride * (acc["count"] - 1) + kind.itemsize * width, offset=start)
        rows = np.lib.stride_tricks.as_strided(raw, (acc["count"], kind.itemsize * width), (stride, 1))
        return np.ascontiguousarray(rows).view(kind).reshape(acc["count"], width)

    points, corners, first = [], [], 0
    for node in doc.get("nodes", []):
        if "mesh" not in node:
            continue
        x, y, z, w = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
        turn = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        scale, move = np.array(node.get("scale", [1.0, 1.0, 1.0])), np.array(node.get("translation", [0.0, 0.0, 0.0]))
        for part in doc["meshes"][node["mesh"]]["primitives"]:
            if part.get("mode", 4) != 4:
                continue
            p = read(part["attributes"]["POSITION"]).astype(np.float64)
            points.append((p * scale) @ turn.T + move)
            order = read(part["indices"]).astype(np.int64).ravel() if "indices" in part else np.arange(len(p))
            corners.append(order.reshape(-1, 3) + first)
            first += len(p)
    if not points:
        raise ValueError(f"{path} has no triangles")
    return np.concatenate(points), np.concatenate(corners)


def crossings(points: np.ndarray, corners: np.ndarray, size: tuple[int, int, int], axis: int) -> np.ndarray:
    """Which voxels are inside, by counting how often a line along one axis through each voxel's middle has
    crossed the surface: an odd count is inside.  `points` are in voxels."""
    a, b = [k for k in range(3) if k != axis]
    na, nb, nc = size[a], size[b], size[axis]
    flips = np.zeros((na, nb, nc + 1), np.int32)
    tri = points[corners]                                   # (M, 3 corners, 3)
    # Lines a hair off the voxels' middles, so none runs exactly through an edge or a corner of a triangle.
    off_a, off_b = 0.5 + 1.37e-4, 0.5 + 2.11e-4
    for t in tri:
        pa, pb, pc = t[:, a], t[:, b], t[:, axis]
        i0, i1 = int(np.ceil(pa.min() - off_a)), int(np.floor(pa.max() - off_a))
        j0, j1 = int(np.ceil(pb.min() - off_b)), int(np.floor(pb.max() - off_b))
        i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, na - 1), min(j1, nb - 1)
        if i0 > i1 or j0 > j1:
            continue
        det = (pb[1] - pb[2]) * (pa[0] - pa[2]) + (pa[2] - pa[1]) * (pb[0] - pb[2])
        if abs(det) < 1e-12:
            continue
        ga, gb = np.meshgrid(np.arange(i0, i1 + 1) + off_a, np.arange(j0, j1 + 1) + off_b, indexing="ij")
        w0 = ((pb[1] - pb[2]) * (ga - pa[2]) + (pa[2] - pa[1]) * (gb - pb[2])) / det
        w1 = ((pb[2] - pb[0]) * (ga - pa[2]) + (pa[0] - pa[2]) * (gb - pb[2])) / det
        w2 = 1.0 - w0 - w1
        hit = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not hit.any():
            continue
        at = w0 * pc[0] + w1 * pc[1] + w2 * pc[2]
        k = np.clip(np.ceil(at - 0.5), 0, nc).astype(np.int64)   # the first voxel whose middle is past the crossing
        ii, jj = np.nonzero(hit)
        np.add.at(flips, (ii + i0, jj + j0, k[hit]), 1)
    inside = (np.cumsum(flips, axis=2)[:, :, :nc] % 2).astype(bool)
    return np.moveaxis(inside, (0, 1, 2), (a, b, axis))


def occupancy(points: np.ndarray, corners: np.ndarray, size: tuple[int, int, int]) -> np.ndarray:
    """Inside or not for every voxel: counted along each of the three axes, and at least two have to agree, so a
    small hole in the mesh spoils only the lines that run through it."""
    votes = sum(crossings(points, corners, size, axis).astype(np.int8) for axis in range(3))
    return votes >= 2


def signed_distance(inside: np.ndarray, reach: int = REACH) -> np.ndarray:
    """How far every voxel's middle is from the surface, in voxels, positive inside, up to `reach`."""
    nx, ny, nz = inside.shape
    far = np.full(inside.shape, np.float32(reach + 1), np.float32)
    padded = np.pad(inside, reach, mode="edge")
    span = np.arange(-reach, reach + 1)
    offsets = np.stack(np.meshgrid(span, span, span, indexing="ij"), -1).reshape(-1, 3)
    lengths = np.linalg.norm(offsets, axis=1)
    keep = (lengths > 0) & (lengths <= reach)
    for index in np.argsort(lengths[keep], kind="stable"):
        (dx, dy, dz), length = offsets[keep][index], lengths[keep][index]
        other = padded[reach + dx:reach + dx + nx, reach + dy:reach + dy + ny, reach + dz:reach + dz + nz] != inside
        far[other & (far > length)] = length                # the nearest voxel of the other kind, nearest first
    depth = np.where(inside, far - 0.5, 0.5 - far)
    # One pass of a 3 x 3 x 3 mean takes the steps of the voxels out of the surface.
    for axis in range(3):
        wide = np.pad(depth, [(1, 1) if a == axis else (0, 0) for a in range(3)], mode="edge")
        n = depth.shape[axis]
        depth = (wide.take(range(0, n), axis) + wide.take(range(1, n + 1), axis) + wide.take(range(2, n + 2), axis)) / 3.0
    return depth


def make_shape(mesh: Path, tall: int, room: tuple[int, int, int]) -> tuple[np.ndarray, float]:
    """The statue's depths on a grid `tall` voxels high that fits in a block of `room` voxels, as (x, y up, z)."""
    points, corners = load_gltf(mesh)
    low, high = points.min(0), points.max(0)
    scale = tall / (high[1] - low[1])
    margin = REACH + 2
    # Room on every side for the distances to fall off in; above the head three voxels of air are enough.
    size = (int(np.ceil((high[0] - low[0]) * scale)) + 2 * margin, tall + 3, int(np.ceil((high[2] - low[2]) * scale)) + 2 * margin)
    if size[0] > room[0] or size[1] > room[1] or size[2] > room[2]:
        raise ValueError(f"a statue {tall} voxels tall needs {size} voxels, more than the block's {room}")
    voxels = (points - low) * scale
    voxels[:, 0] += (size[0] - (high[0] - low[0]) * scale) / 2    # in the middle, standing on the grid's floor
    voxels[:, 2] += (size[2] - (high[2] - low[2]) * scale) / 2
    inside = occupancy(voxels, corners, size)
    return signed_distance(inside), scale


def write_shape(path: Path, depth: np.ndarray) -> float:
    unit = (REACH + 0.5) / 127.0
    counts = np.clip(np.rint(depth / unit), -127, 127).astype(np.int8)
    nx, ny, nz = counts.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"SSH1" + struct.pack("<iiif", nx, ny, nz, unit))
        f.write(np.ascontiguousarray(np.transpose(counts[:, ::-1, :], (2, 1, 0))).tobytes())   # (z, y from the top, x)
    return unit


def main() -> None:
    ap = argparse.ArgumentParser(description="Turn a statue's mesh into the shape the Unreal sim starts from.")
    ap.add_argument("--mesh", type=Path, default=MESH, help="a .gltf with its .bin beside it")
    ap.add_argument("--out", type=Path, required=True, help="where to write the shape, e.g. <project>/SliceData/statue/statue.shape")
    ap.add_argument("--tall", type=int, default=154, help="how many voxels tall the statue stands")
    ap.add_argument("--block", type=int, nargs=3, default=(224, 160, 160), metavar=("X", "Y", "Z"), help="the block's size in voxels")
    ap.add_argument("--picture", type=Path, help="also save pictures of the shape from the front and the side")
    args = ap.parse_args()
    depth, scale = make_shape(args.mesh, args.tall, tuple(args.block))
    write_shape(args.out, depth)
    inside = depth > 0
    print(f"{args.out}: {depth.shape[0]} x {depth.shape[1]} x {depth.shape[2]} voxels, {int(inside.sum())} inside "
          f"({100.0 * inside.mean():.0f}% of the grid), one voxel is {1000.0 / scale:.2f} mm of the mesh")
    if args.picture:
        from PIL import Image

        def view(axis: int) -> np.ndarray:      # how much stone a line through the statue passes, as a picture
            thick = inside.sum(axis).astype(np.float32)
            return (255 * thick / max(thick.max(), 1.0)).astype(np.uint8)
        front, side = view(2).T[::-1], view(0)[::-1]
        sheet = np.zeros((max(front.shape[0], side.shape[0]), front.shape[1] + side.shape[1] + 8), np.uint8)
        sheet[:front.shape[0], :front.shape[1]] = front
        sheet[:side.shape[0], front.shape[1] + 8:] = side
        args.picture.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(sheet).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.NEAREST).save(args.picture)


if __name__ == "__main__":
    main()
