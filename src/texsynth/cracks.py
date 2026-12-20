"""A network that decides where the cracks of a hammer blow go.

``texsynth.blow`` simulates a blow and the cracks that run out from it.  That
takes thousands of small time steps.  ``CrackNet`` learns the outcome: from
the toughness of the piece around the point that was hit, the outline of the
piece, the direction of the fibres in wood and the strength of the blow, it
gives the chance that a crack runs through each place.  How many cracks there
are, which way they leave the point and how they bend all come from it.

The map it reads and writes is drawn around the point that was hit.  Columns
are ``ANGLES`` directions and rows are ``RINGS`` distances that grow by a
constant factor, so a small patch of the map is a small undistorted patch of
the section, and turning the piece only shifts the map sideways.  The
convolutions wrap around in that direction.

``trace`` then reads the cracks off the map as the most likely paths from the
point to the edge of the piece.  A crack that does not reach the edge leaves
the piece whole, so it is not returned, and a blow that is too weak returns
nothing.

The map is a section of the piece across the blow.  A blow that comes in at a
slant is cut across at that slant, so its cracks run into the stone the way
the hammer went (``drive``, ``columns``).  The outline is then the piece as
the hammer sees it, and the toughness of a place is read along the hammer's
way through the piece.

Lengths here are in voxels of the block.  ``pages/assets/cracks.js`` mirrors
this file.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .solid import noise_volume

ANGLES, RINGS = 128, 64
TURN = 2.0 * math.pi / ANGLES    # one column, in radians; a row is the same step in the logarithm of the distance
FIRST = 12.5                     # distance of the first ring
CELL = 1.5                       # voxels per cell of the simulation
PRESSURE = 0.62                  # pressure in the simulation of a blow of energy 1; it grows with the square root
INSET = 14.0                     # a hammer head is wide: its push is centred at least this far from the edge
FIBRE = 5.5                      # how much dearer it is to cut wood fibres than to split them apart
CHANNELS = 6
DEPTHS = 8                       # layers of the block that are read below the point
FLAWS = ((12, 3020), (40, 3021))  # cell size and hash level of the flaws no color shows
DISORDER = 0.25
VEIN = {"pine": 0.3}             # how much weaker the darkest parts of a material are; 0.8 where not listed
APART = 8                        # columns that stay free on both sides of a crack
LIKELY = 0.4                     # a path has to be more likely than this, on average
STEEP = 45.0                     # a hammer bites up to this many degrees from straight on; beyond that it slips
SLIVER = 0.03                    # a smaller share of the piece than this between two cracks is no piece: one of the two goes


def inset(planes, at) -> np.ndarray:
    """The point nearest to ``at`` that is ``INSET`` inside every half-plane (normal, limit), or as far in as fits.

    Found by stepping away from the edge that is too close, over and over.
    """
    at = np.array(at, np.float64)
    for depth in (INSET, INSET / 2, INSET / 4, 0.0):
        p = at.copy()
        for _ in range(60):
            gap = [limit - n @ p - depth for n, limit in planes]
            k = int(np.argmin(gap))
            if gap[k] >= -1e-6:
                return p
            p += planes[k][0] * gap[k]
    return at


def drive(direction, normal):
    """The way a hammer goes in, and the share of its energy that does, for a blow along ``direction``.

    ``normal`` points out of the face that is hit.  Up to ``STEEP`` degrees
    from straight on, the blow goes in the way it came.  Past that the
    hammer slips: what is left of it goes in at ``STEEP`` degrees.
    """
    d, n = (np.asarray(v, np.float64) / np.linalg.norm(v) for v in (direction, normal))
    straight, bite = float(-d @ n), math.cos(math.radians(STEEP))
    if straight >= bite:
        return d, 1.0
    if straight <= 0.0:
        raise ValueError("the blow does not go into the face")
    side = d + straight * n
    return (side / np.linalg.norm(side) * math.sin(math.radians(STEEP)) - n * bite), straight / bite


def columns(rows, points, direction):
    """Where lines along ``direction`` run through a convex piece.

    ``rows`` are its half-spaces (normal, limit) and ``points`` (..., 3) a
    point on every line.  Returns how far along the line it enters and leaves
    the piece, and the row it enters through.  A line that misses the piece
    leaves before it enters.
    """
    enter, leave = np.full(points.shape[:-1], -np.inf), np.full(points.shape[:-1], np.inf)
    through = np.zeros(points.shape[:-1], int)
    for k, (normal, limit) in enumerate(rows):
        slope, rest = float(np.dot(normal, direction)), limit - points @ normal
        if slope > 1e-9:
            leave = np.minimum(leave, rest / slope)
        elif slope < -1e-9:
            at = rest / slope
            through = np.where(at > enter, k, through)
            enter = np.maximum(enter, at)
        else:
            leave = np.where(rest < 0, -np.inf, leave)
    return enter, leave, through


def outline(points) -> list:
    """The convex outline of points (N, 2) as half-planes (normal, limit)."""
    points = np.unique(np.round(np.asarray(points, np.float64), 6), axis=0)       # sorted by x, then y
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def chain(run):
        hull = []
        for p in run:
            while len(hull) > 1 and cross(hull[-2], hull[-1], p) <= 1e-9:
                hull.pop()
            hull.append(p)
        return hull[:-1]
    hull = chain(points) + chain(points[::-1])
    sides = []
    for a, b in zip(hull, hull[1:] + hull[:1]):                                   # counterclockwise, so outward is to the right
        n = np.array([b[1] - a[1], a[0] - b[0]]) / np.linalg.norm(b - a)
        sides.append((n, float(n @ a)))
    return sides


def rings() -> np.ndarray:
    return FIRST * np.exp(np.arange(RINGS) * TURN)


def polar_points(sub: int = 2):
    """Points of the map, (RINGS * sub, ANGLES * sub, 2), as steps in voxels from the point that was hit."""
    k = (np.arange(RINGS * sub) + 0.5) / sub - 0.5
    a = ((np.arange(ANGLES * sub) + 0.5) / sub - 0.5) * TURN
    r = FIRST * np.exp(k * TURN)
    return np.stack([r[:, None] * np.cos(a)[None], r[:, None] * np.sin(a)[None]], -1)


def flaws(seed: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Smooth hashed noise of about unit variance at any points (u, v) of a section, in voxels."""
    total = np.zeros(np.shape(u))
    for size, level in FLAWS:
        x, y = np.asarray(u, np.float64) / size, np.asarray(v, np.float64) / size
        i, j = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        i0, j0 = int(i.min()), int(j.min())
        lattice = noise_volume(seed, i0, j0, 0, int(i.max()) - i0 + 2, int(j.max()) - j0 + 2, 1, 1, level)[0, 0].numpy()
        fx, fy, i, j = x - i, y - j, i - i0, j - j0
        total += ((lattice[j, i] * (1 - fx) + lattice[j, i + 1] * fx) * (1 - fy)
                  + (lattice[j + 1, i] * (1 - fx) + lattice[j + 1, i + 1] * fx) * fy)
    return total / (math.sqrt(len(FLAWS)) * 2.0 / 3.0)


def softness(color, luminance, material: str):
    """Toughness from the color (..., 3) in [0, 1]: 1, and less where the material is dark, because veins are weak."""
    low, high = luminance
    bright = color[..., 0] * 0.299 + color[..., 1] * 0.587 + color[..., 2] * 0.114
    dark = 1.0 - ((bright - low) / (high - low)).clip(0.0, 1.0)
    t = ((dark - 0.4) / 0.4).clip(0.0, 1.0)
    return 1.0 - VEIN.get(material, 0.8) * t * t * (3.0 - 2.0 * t)


def depth_weights() -> np.ndarray:
    """Share of each of the ``DEPTHS`` layers: a crack starts at the top, so the top counts more."""
    w = np.exp(-2.0 * (np.arange(DEPTHS) + 0.5) / DEPTHS)
    return w / w.sum()


def features(toughness, inside, energy: float, grain=(0.0, 0.0)) -> np.ndarray:
    """The network's input (CHANNELS, RINGS, ANGLES).

    ``toughness`` and ``inside`` are given at ``polar_points(sub)`` and
    averaged to the map.  ``grain`` is the direction of the fibres in the
    section, shorter where they dip out of it, and (0, 0) for stone.
    """
    sub = toughness.shape[0] // RINGS
    mean = lambda x: np.asarray(x, np.float64).reshape(RINGS, sub, ANGLES, sub).mean((1, 3))
    area = mean(inside)
    tough = mean(np.log(toughness) * inside) / np.maximum(area, 1e-6)
    angle = np.arange(ANGLES) * TURN
    strong = grain[0] ** 2 + grain[1] ** 2
    along = 2.0 * (angle - math.atan2(grain[1], grain[0]))
    row = np.ones((RINGS, 1))
    return np.stack([tough, area, np.full((RINGS, ANGLES), math.log(energy)),
                     np.repeat(np.linspace(-1.0, 1.0, RINGS)[:, None], ANGLES, 1),
                     row * strong * np.cos(along), row * strong * np.sin(along)]).astype(np.float32)


class CrackNet(nn.Module):
    """Map of the piece around a blow, (B, CHANNELS, RINGS, ANGLES) -> logits of a crack, (B, RINGS, ANGLES)."""

    def __init__(self, widths=(32, 64, 96), dropout: float = 0.0):
        super().__init__()
        self.widths, self.drop = tuple(widths), nn.Dropout2d(dropout)
        a, b, c = self.widths
        conv = lambda i, o, s=1: nn.Conv2d(i, o, 3, stride=s)
        self.inp, self.down1, self.mid1 = conv(CHANNELS, a, 2), conv(a, b, 2), conv(b, b)
        self.down2, self.body1, self.body2, self.body3 = conv(b, c, 2), conv(c, c), conv(c, c), conv(c, c)
        self.up1, self.up2, self.up3, self.out = conv(c + b, b), conv(b + a, a), conv(a + CHANNELS, a // 2), conv(a // 2, 1)
        nn.init.constant_(self.out.bias, -3.0)

    def config(self) -> dict:
        return {"widths": list(self.widths)}

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        def run(layer, x):                           # directions wrap around, distances do not
            return layer(F.pad(F.pad(x, (1, 1, 0, 0), mode="circular"), (0, 0, 1, 1)))
        act = F.silu
        up = lambda x: F.interpolate(x, scale_factor=2, mode="nearest")
        fine = act(run(self.inp, x))
        half = act(run(self.down1, fine))
        half = self.drop(half + act(run(self.mid1, half)))
        y = act(run(self.down2, half))
        for layer in (self.body1, self.body2, self.body3):
            y = y + self.drop(act(run(layer, y)))
        y = act(run(self.up1, torch.cat([up(y), half], 1)))
        y = act(run(self.up2, torch.cat([up(y), fine], 1)))
        y = act(run(self.up3, torch.cat([up(y), x], 1)))
        return run(self.out, y)[:, 0]


def trace(chance: np.ndarray, area: np.ndarray, likely: float = LIKELY, most: int = 8) -> list[np.ndarray]:
    """Cracks in a map of chances (RINGS, ANGLES), the surest first.

    Each is the column of the crack at every ring it passes, as fractions,
    up to the first ring outside the piece.  A path moves at most two columns
    from ring to ring.  Paths keep ``APART`` columns from each other, so of a
    crack that forks only one branch is kept.
    """
    cost = math.log(likely) - np.log(np.clip(chance, 1e-4, 1.0))
    out = area < 0.5
    found = []
    for _ in range(most):
        value, step = np.zeros(ANGLES), np.zeros((RINGS, ANGLES), int)
        for k in range(RINGS - 1, -1, -1):
            options = np.stack([np.roll(value, -d) + 0.05 * abs(d) for d in (-2, -1, 0, 1, 2)])
            step[k] = options.argmin(0)
            value = np.where(out[k], 0.0, cost[k] + options[step[k], np.arange(ANGLES)])
        a = int(value.argmin())
        if value[a] >= 0:
            break
        path = []
        for k in range(RINGS):
            if out[k, a]:
                break
            near = (a + np.arange(-2, 3)) % ANGLES                  # the middle of the ridge, between columns
            weight = chance[k, near] + 1e-6
            path.append(a + float((weight * np.arange(-2, 3)).sum() / weight.sum()))
            cost[k, (a + np.arange(-APART, APART + 1)) % ANGLES] = 1e3
            a = (a + step[k, a] - 2) % ANGLES
        path = np.unwrap(np.array(path) * TURN) / TURN
        if len(path) > 4:
            smooth = np.convolve(np.pad(path, 1, mode="edge"), (0.25, 0.5, 0.25), mode="valid")
            path = np.concatenate([path[:1], smooth[1:-1], path[-1:]])
        found.append(path)
    return found


def thin(found: list[np.ndarray], sound: np.ndarray, least: float) -> list[np.ndarray]:
    """Drops cracks until every two neighbours have at least ``least`` between them.

    found   cracks from ``trace``, the surest first
    sound   how much material each place of the map holds, (RINGS, ANGLES)

    Two cracks always stay, because they cut off a chip however small it is.
    """
    found = list(found)
    while len(found) > 2:
        order = sorted(range(len(found)), key=lambda k: found[k][0] % ANGLES)
        held = [np.concatenate([p, np.full(RINGS - len(p), p[-1])]) for p in found]
        between = []
        for a, b in zip(order, order[1:] + order[:1]):
            wide = (held[b] - held[a]) % ANGLES
            column = (np.arange(ANGLES)[None] - held[a][:, None]) % ANGLES
            between.append(float((sound * (column < wide[:, None])).sum()))
        k = int(np.argmin(between))
        if between[k] >= least:
            break
        a, b = order[k], order[(k + 1) % len(order)]
        before, after = between[k - 1], between[(k + 1) % len(order)]
        # Drop the one with too little on its other side as well, or else the less sure one.
        found.pop(max(a, b) if min(before, after) >= least else a if before < after else b)
    return found


def weight() -> np.ndarray:
    """Voxels of the section at each place of the map, (RINGS, 1)."""
    return (rings()[:, None] * TURN) ** 2


def read(chance: np.ndarray, area: np.ndarray, likely: float = LIKELY) -> list[np.ndarray]:
    """The cracks of a map of chances, without those that would leave only a splinter between them."""
    sound = area * weight()
    return thin(trace(chance, area, likely), sound, SLIVER * sound.sum())


class Cracks:
    """A trained crack network with the recipe that turns a struck piece into its input."""

    def __init__(self, net: CrackNet, meta: dict):
        self.net, self.meta = net.eval(), meta

    @classmethod
    def load(cls, path) -> "Cracks":
        meta = torch.load(path, map_location="cpu", weights_only=False)
        if meta.get("kind") != "cracks":
            raise ValueError(f"{path} is not a crack network checkpoint")
        net = CrackNet(**meta["cfg"])
        net.load_state_dict(meta["state"])
        return cls(net, meta)

    def handles(self, material: str) -> bool:
        return material in self.meta["luminance"]

    def softness(self, color, material: str):
        """Toughness of colors in [0, 1], against the brightness range of the material."""
        return softness(color, self.meta["luminance"][material], material)

    @torch.no_grad()
    def chance(self, x: np.ndarray) -> np.ndarray:
        """The chance of a crack at every place of the map, for the input from ``features``."""
        return torch.sigmoid(self.net(torch.from_numpy(x)[None]))[0].numpy()

    def predict(self, x: np.ndarray) -> list[np.ndarray]:
        """The cracks for the input ``x`` from ``features``, as ``read`` gives them."""
        return read(self.chance(x), x[1], self.meta.get("likely", LIKELY))
