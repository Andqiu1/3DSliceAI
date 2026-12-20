"""Cut faces: the surface exposed when an object is cut by a plane.

A cut is described in the object's own local space, so its texture stays
attached to the pieces as they move.  The face is addressed by an integer
pixel lattice on the plane, and its color and relief are deterministic
functions of (object seed, plane, lattice coordinate).  Both halves of a cut
read the same fields at the same coordinates, so they share one surface and
interlock: one half has the surface facing along the plane normal, the other
has the same surface facing the opposite way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .noise import noise_field
from .region import generate_region, generate_region_float
from .solid import solid_face

_MASK = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_NORMAL_STEPS = 1 << 15          # grid the unit normal is snapped to
_HEIGHT_LEVEL = 1000             # noise levels used for relief, clear of the generator's
_RING_LEVEL = 10_000             # first noise level used for the 3D ring field
_SQRT3 = float(np.sqrt(3.0))
HEIGHT_MAX = 65535               # relief is stored as uint16


def _mix64(z: int) -> int:
    """SplitMix64 finalizer on Python integers."""
    z &= _MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
    return z ^ (z >> 31)


@dataclass(frozen=True)
class CutPlane:
    """A plane through an object, in a canonical form.

    Any description of the same plane (another point on it, the normal flipped
    or scaled) gives an equal ``CutPlane``, so both halves of a cut address
    the same lattice and the same seed.
    """

    normal_q: tuple[int, int, int]   # unit normal on an integer grid, first non-zero component positive
    offset_px: int                   # signed distance from the object origin along the normal, in pixels
    pixels_per_unit: float

    @classmethod
    def from_point_normal(cls, point, normal, pixels_per_unit: float) -> "CutPlane":
        n = np.asarray(normal, np.float64)
        length = float(np.linalg.norm(n))
        if not length > 0:
            raise ValueError("normal must be non-zero")
        q = np.rint(n / length * _NORMAL_STEPS).astype(np.int64)
        if q[np.nonzero(q)[0][0]] < 0:
            q = -q
        normal_q = tuple(int(c) for c in q)
        unit = q / np.linalg.norm(q)
        offset = float(np.dot(unit, np.asarray(point, np.float64))) * pixels_per_unit
        return cls(normal_q, int(round(offset)), float(pixels_per_unit))

    @property
    def normal(self) -> np.ndarray:
        q = np.array(self.normal_q, np.float64)
        return q / np.linalg.norm(q)

    @property
    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        """Unit vectors (u, v) spanning the plane, with u x v = normal."""
        n = self.normal
        helper = np.zeros(3)
        helper[int(np.argmin(np.abs(self.normal_q)))] = 1.0
        u = np.cross(helper, n)
        u /= np.linalg.norm(u)
        return u, np.cross(n, u)

    def seed(self, object_seed: int) -> int:
        """Seed for this plane's fields: differs per object, direction and depth."""
        z = _mix64(int(object_seed))
        for value in (*self.normal_q, self.offset_px):
            z = _mix64((z + _GOLDEN) ^ _mix64(value & _MASK))
        return z

    def to_pixels(self, points) -> tuple[np.ndarray, np.ndarray]:
        """Lattice coordinates (u, v) of object-space points projected onto the plane."""
        u_axis, v_axis = self.axes
        p = np.asarray(points, np.float64) * self.pixels_per_unit
        return np.rint(p @ u_axis).astype(np.int64), np.rint(p @ v_axis).astype(np.int64)

    def to_object(self, u, v, lift=0.0) -> np.ndarray:
        """Object-space points for lattice coordinates, raised ``lift`` units along the normal."""
        u_axis, v_axis = self.axes
        u = np.asarray(u, np.float64)[..., None]
        v = np.asarray(v, np.float64)[..., None]
        on_plane = (self.offset_px * self.normal + u * u_axis + v * v_axis) / self.pixels_per_unit
        return on_plane + np.asarray(lift, np.float64)[..., None] * self.normal


def _cells(coords: np.ndarray, spacing: int) -> tuple[np.ndarray, np.ndarray]:
    """Lattice cell index and smoothed position inside the cell for integer coordinates."""
    cell = coords // spacing                      # floors, also for negative coordinates
    t = (coords - cell * spacing) / float(spacing)
    return cell, t * t * (3.0 - 2.0 * t)


def fractal_height(seed: int, u0: int, v0: int, w: int, h: int, octaves: int = 7,
                   roughness: float = 0.8, stretch: tuple[int, int] = (1, 1)) -> np.ndarray:
    """Relief for the window [u0, u0+w) x [v0, v0+h) as uint16 (h, w).

    A sum of hashed lattices at spacings 2, 4, ... 2**octaves pixels.  Each
    value depends only on its absolute coordinate, so separate windows agree
    exactly where they overlap.  ``roughness`` near 1 favors large smooth
    features and near 0 favors fine ones.  ``stretch`` multiplies the lattice
    spacing along u and v, which elongates features along one direction (for
    example along the grain of split wood).
    """
    us = np.arange(u0, u0 + w, dtype=np.int64)
    vs = np.arange(v0, v0 + h, dtype=np.int64)
    total = np.zeros((h, w), np.float64)
    weight_sum = 0.0
    for octave in range(1, octaves + 1):
        cu, tu = _cells(us, (2 ** octave) * int(stretch[0]))
        cv, tv = _cells(vs, (2 ** octave) * int(stretch[1]))
        lattice = noise_field(seed, int(cu[0]), int(cv[0]), int(cu[-1] - cu[0]) + 2,
                              int(cv[-1] - cv[0]) + 2, 1, level=_HEIGHT_LEVEL + octave)
        lattice = lattice[0].numpy().astype(np.float64)
        i, j = cu - cu[0], cv - cv[0]
        tu, tv = tu[None, :], tv[:, None]
        top = lattice[np.ix_(j, i)] * (1.0 - tu) + lattice[np.ix_(j, i + 1)] * tu
        bottom = lattice[np.ix_(j + 1, i)] * (1.0 - tu) + lattice[np.ix_(j + 1, i + 1)] * tu
        weight = float(2 ** octave) ** roughness
        total += weight * (top * (1.0 - tv) + bottom * tv)
        weight_sum += weight
    unit = 0.5 + total / (weight_sum * 2.0 * _SQRT3)
    return np.floor(np.clip(unit, 0.0, 1.0) * HEIGHT_MAX + 0.5).astype(np.uint16)


def model_height(model, seed: int, u0: int, v0: int, w: int, h: int, tile: int = 512,
                 device: str = "cpu", code=None) -> np.ndarray:
    """Relief from a generator's displacement output as uint16 (h, w).

    Uses channel 3 of a model with color and displacement outputs, or channel 0
    of a displacement-only model.  The 16-bit rounding absorbs most float
    drift, so windows generated separately differ by at most one step.
    ``code`` is the texture code of a shared model.
    """
    channel = 3 if model.cfg.out_ch >= 4 else 0
    model = model.to(device).eval()
    out = np.empty((h, w), np.uint16)
    for ty in range(0, h, tile):
        for tx in range(0, w, tile):
            tw, th = min(tile, w - tx), min(tile, h - ty)
            f = generate_region_float(model, seed, u0 + tx, v0 + ty, tw, th, device, code)[channel]
            out[ty:ty + th, tx:tx + tw] = (f.clamp(0, 1) * HEIGHT_MAX + 0.5).floor().to(torch.int32).numpy()
    return out


def cut_face(plane: CutPlane, object_seed: int, u0: int, v0: int, w: int, h: int, color_model,
             height_model=None, tile: int = 512, roughness: float = 0.8,
             stretch: tuple[int, int] = (1, 1), device: str = "cpu",
             fracture: float = 0.0, code=None) -> tuple[np.ndarray, np.ndarray]:
    """Color and relief of a cut face for lattice window [u0, u0+w) x [v0, v0+h).

    Returns ``(color, height)``: uint8 (h, w, 3) and uint16 (h, w).  Color
    comes from ``color_model``.  Relief comes from ``height_model``, or from
    ``color_model`` when it also outputs displacement, or from
    ``fractal_height`` when no model provides it.  ``device`` is where the
    models run (see ``texsynth.device.pick_device``).  ``code`` is the texture
    code when ``color_model`` is a shared model of many textures.

    ``fracture`` from 0 to 1 mixes hashed fracture noise (``fractal_height``)
    into a learned relief: 0 keeps the learned relief alone and 1 replaces it.
    A break in stone is rougher than the weathered surface the height map was
    photographed from, and this adds that roughness.  The mix is a fixed
    function of the two reliefs, so both halves of a cut still get the same
    surface.
    """
    if not 0.0 <= fracture <= 1.0:
        raise ValueError("fracture must be between 0 and 1")
    seed = plane.seed(object_seed)
    color = generate_region(color_model, seed, u0, v0, w, h, tile, device, code)[..., :3]
    if height_model is None and color_model.cfg.out_ch >= 4:
        height_model = color_model
    if height_model is None:
        return color, fractal_height(seed, u0, v0, w, h, roughness=roughness, stretch=stretch)
    height = model_height(height_model, seed, u0, v0, w, h, tile, device,
                          code if height_model is color_model else None)
    return color, _add_fracture(height, fracture, seed, u0, v0, roughness, stretch)


def _add_fracture(height: np.ndarray, fracture: float, seed: int, u0: int, v0: int, roughness: float,
                  stretch: tuple[int, int]) -> np.ndarray:
    """Mix hashed fracture noise into a relief: 0 leaves it alone, 1 replaces it."""
    if fracture == 0.0:
        return height
    h, w = height.shape
    noise = fractal_height(seed, u0, v0, w, h, roughness=roughness, stretch=stretch)
    mixed = (1.0 - fracture) * height.astype(np.float64) + fracture * noise.astype(np.float64)
    return np.floor(mixed + 0.5).astype(np.uint16)


def solid_cut_face(plane: CutPlane, object_seed: int, u0: int, v0: int, w: int, h: int, solid_model,
                   tile: int = 96, roughness: float = 0.8, stretch: tuple[int, int] = (1, 1),
                   device: str = "cpu", fracture: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Color and relief of a cut face read from a 3D solid texture (``texsynth.solid``).

    Same result types as ``cut_face``.  The solid is a field over the object's
    own space, one voxel per pixel, seeded by the object alone.  The face is
    that field on the plane, so it continues the pattern of every other face
    and cut of the same object, where ``cut_face`` gives each plane a texture
    of its own.  ``fracture`` mixes hashed fracture noise into the relief as
    in ``cut_face``.
    """
    if not 0.0 <= fracture <= 1.0:
        raise ValueError("fracture must be between 0 and 1")
    u_axis, v_axis = plane.axes
    origin = plane.offset_px * plane.normal + u0 * u_axis + v0 * v_axis
    color, height = solid_face(solid_model, object_seed, origin, u_axis, v_axis, w, h, tile, device)
    if height is None:
        height = fractal_height(plane.seed(object_seed), u0, v0, w, h, roughness=roughness, stretch=stretch)
        return color, height
    return color, _add_fracture(height, fracture, plane.seed(object_seed), u0, v0, roughness, stretch)


def _zigzag(k: int) -> int:
    """Map any integer to a distinct non-negative one."""
    return 2 * k if k >= 0 else -2 * k - 1


def lattice_noise_3d(seed: int, points, spacing: float) -> np.ndarray:
    """Smooth hashed noise in [-1, 1] at 3D points, on a lattice of the given spacing.

    The value depends only on the point, so it is the same on every plane that
    passes through it.
    """
    p = np.asarray(points, np.float64) / spacing
    cell = np.floor(p).astype(np.int64)
    t = p - cell
    t = t * t * (3.0 - 2.0 * t)
    flat = cell.reshape(-1, 3)
    low, high = flat.min(0), flat.max(0) + 1
    nx, ny = int(high[0] - low[0]) + 1, int(high[1] - low[1]) + 1
    slabs = np.stack([
        noise_field(seed, int(low[0]), int(low[1]), nx, ny, 1, level=_RING_LEVEL + _zigzag(z))[0].numpy()
        for z in range(int(low[2]), int(high[2]) + 1)
    ]).astype(np.float64)
    i, j, k = (cell[..., axis] - low[axis] for axis in range(3))
    tx, ty, tz = t[..., 0], t[..., 1], t[..., 2]

    def along_x(dk, dj):
        return slabs[k + dk, j + dj, i] * (1.0 - tx) + slabs[k + dk, j + dj, i + 1] * tx

    near = along_x(0, 0) * (1.0 - ty) + along_x(0, 1) * ty
    far = along_x(1, 0) * (1.0 - ty) + along_x(1, 1) * ty
    return (near * (1.0 - tz) + far * tz) / _SQRT3


def ring_field(plane: CutPlane, object_seed: int, u0: int, v0: int, w: int, h: int,
               pith_point=(0.0, 0.0, 0.0), pith_axis=(0.0, 0.0, 1.0), ring_width: float = 0.05,
               wobble: float = 1.0, wobble_scale: float = 0.4, grain_stretch: float = 8.0) -> np.ndarray:
    """Growth-ring coordinate of every pixel of a cut face, as float32 (h, w).

    The value is the distance from the trunk's center line (the pith) in ring
    widths, bent by smooth hashed noise.  It depends only on the object-space
    position, so rings continue from one face to the next and through any
    later cut.  ``wobble`` is the size of the bends in ring widths,
    ``wobble_scale`` their extent across the trunk in object units, and
    ``grain_stretch`` how much longer they run along the trunk.
    """
    uu, vv = np.meshgrid(np.arange(u0, u0 + w), np.arange(v0, v0 + h))
    axis = np.asarray(pith_axis, np.float64)
    axis = axis / np.linalg.norm(axis)
    relative = plane.to_object(uu, vv) - np.asarray(pith_point, np.float64)
    # Plain elementwise arithmetic, so a pixel gets the same bits in any window.
    along = relative[..., 0] * axis[0] + relative[..., 1] * axis[1] + relative[..., 2] * axis[2]
    radial = relative - along[..., None] * axis
    distance = np.sqrt(radial[..., 0] ** 2 + radial[..., 1] ** 2 + radial[..., 2] ** 2)
    bend = lattice_noise_3d(object_seed, radial + (along / grain_stretch)[..., None] * axis, wobble_scale)
    return (distance / ring_width + wobble * bend).astype(np.float32)


def cap_mesh(plane: CutPlane, height: np.ndarray, u0: int, v0: int, amplitude: float,
             step: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangle mesh of the cut surface for the half on the negative side of the plane.

    ``height`` is the uint16 relief for the window starting at (u0, v0) and
    ``amplitude`` is its full depth in object units, centered on the plane.
    Returns ``(vertices, uvs, faces)``: (N, 3) object-space points, (N, 2)
    texture coordinates and (M, 3) vertex indices wound counter-clockwise when
    seen from the positive side.  The other half uses the same vertices with
    ``flip_faces(faces)``.
    """
    rows, cols = height.shape
    js, cs = np.arange(0, rows, step), np.arange(0, cols, step)
    lift = (height[np.ix_(js, cs)].astype(np.float64) / HEIGHT_MAX - 0.5) * amplitude
    uu, vv = np.meshgrid(u0 + cs, v0 + js)
    vertices = plane.to_object(uu, vv, lift).reshape(-1, 3)
    uvs = np.stack([(uu - u0) / max(cols - 1, 1), (vv - v0) / max(rows - 1, 1)], -1).reshape(-1, 2)
    index = np.arange(lift.size).reshape(lift.shape)
    a, b, c, d = index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]
    faces = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3),
                            np.stack([a, c, d], -1).reshape(-1, 3)])
    return vertices, uvs, faces


def flip_faces(faces: np.ndarray) -> np.ndarray:
    """Reverse the winding, giving the surface of the half on the positive side."""
    return faces[:, ::-1].copy()


def write_obj(path, vertices: np.ndarray, uvs: np.ndarray, faces: np.ndarray) -> None:
    """Write a mesh as a Wavefront OBJ file."""
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices]
    lines += [f"vt {s:.6f} {t:.6f}" for s, t in uvs]
    lines += [f"f {a}/{a} {b}/{b} {c}/{c}" for a, b, c in faces + 1]
    with open(path, "w", encoding="ascii") as file:
        file.write("\n".join(lines) + "\n")
