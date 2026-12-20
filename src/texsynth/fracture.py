"""Break surfaces from a fracture model: the physics the split training learns from.

Griffith's criterion says a brittle solid breaks where the new surface costs
the least energy.  Making a piece of crack surface costs the material's local
toughness times its area, and the cost can depend on which way the piece
faces: splitting wood between its fibres is cheap, cutting across them is
not.  The break through a slab is then the surface, separating its bottom
from its top, with the least total cost.

Here a small piece of surface with unit normal n at a point costs

    toughness(point) * |(a_x n_x, a_y n_y, a_z n_z)|

per unit area, where ``anisotropy = (a_x, a_y, a_z)``.  ``break_surface``
finds the least-cost surface as a continuous minimum cut: a field u in [0, 1]
that is 1 on the bottom layer and 0 on the top one and minimizes the weighted
total variation, whose level sets are least-cost surfaces.  It is solved by
primal-dual iterations (Chambolle and Pock, 2011) with diagonal
preconditioning, coarse to fine.  The sides wrap around, so the result tiles.

This is a quasi-static model.  It has no impact point, no crack speed and no
stress field, so it gives the rough, faceted surface of a break that follows
the weak parts of the material, not the ripples a fast crack leaves.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _gradient(u: torch.Tensor) -> torch.Tensor:
    """Forward differences of (D, H, W) along x, y, z: (3, D, H, W).  x and y wrap; z stops at the top."""
    dz = torch.zeros_like(u)
    dz[:-1] = u[1:] - u[:-1]
    return torch.stack([torch.roll(u, -1, 2) - u, torch.roll(u, -1, 1) - u, dz])


def _gradient_transpose(w: torch.Tensor) -> torch.Tensor:
    """The transpose of ``_gradient``: (3, D, H, W) -> (D, H, W)."""
    wz = w[2].clone()
    wz[-1] = 0
    out = torch.roll(w[0], 1, 2) - w[0] + torch.roll(w[1], 1, 1) - w[1] - wz
    out[1:] += wz[:-1]
    return out


def surface_energy(u: torch.Tensor, toughness: torch.Tensor, anisotropy=(1.0, 1.0, 1.0)) -> float:
    """Total cost of the surface that the field ``u`` (D, H, W) describes."""
    scale = torch.tensor(anisotropy, dtype=u.dtype, device=u.device).view(3, 1, 1, 1)
    return float((toughness * (scale * _gradient(u)).norm(dim=0)).sum())


def flat_surface(depth: int, height: int, width: int, level: int, device="cpu") -> torch.Tensor:
    """The field of a flat break between layers ``level - 1`` and ``level``."""
    u = torch.zeros(depth, height, width, device=device)
    u[:level] = 1.0
    return u


def _solve(toughness, scale, u, iterations):
    """Primal-dual iterations for the least-cost surface, starting from the field ``u``."""
    weight = toughness[None] * scale                                   # (3, D, H, W): cost per axis
    sigma = 1.0 / (2.0 * weight.amax(dim=0))                           # dual step per voxel
    below = torch.stack([torch.roll(weight[0], 1, 2), torch.roll(weight[1], 1, 1),
                         torch.cat([torch.zeros_like(weight[2][:1]), weight[2][:-1]])])
    tau = 1.0 / (weight + below).sum(0)                                # primal step per voxel
    q = torch.zeros_like(weight)
    ahead = u.clone()
    for _ in range(iterations):
        q = q + sigma * (weight * _gradient(ahead))
        q = q / q.norm(dim=0).clamp(min=1.0)                           # project onto the unit ball
        previous = u
        u = (u - tau * _gradient_transpose(weight * q)).clamp(0.0, 1.0)
        u[0], u[-1] = 1.0, 0.0                                         # bottom is one side, top the other
        ahead = 2.0 * u - previous
    return u


@torch.no_grad()
def break_field(toughness: torch.Tensor, anisotropy=(1.0, 1.0, 1.0), iterations=(600, 300, 150)) -> torch.Tensor:
    """The field u (D, H, W) of the least-cost break through a slab of ``toughness`` (D, H, W).

    ``iterations`` gives the number of solver steps per level, coarsest
    first; each level doubles the resolution of the one before.  Sizes must
    be divisible by 2 ** (levels - 1).
    """
    levels = len(iterations)
    if any(n % 2 ** (levels - 1) for n in toughness.shape):
        raise ValueError(f"slab size {tuple(toughness.shape)} must be divisible by {2 ** (levels - 1)}")
    if not (toughness > 0).all():
        raise ValueError("toughness must be positive everywhere")
    scale = torch.tensor(anisotropy, dtype=toughness.dtype, device=toughness.device).view(3, 1, 1, 1)
    pyramid = [toughness]
    for _ in range(levels - 1):
        pyramid.append(F.avg_pool3d(pyramid[-1][None, None], 2)[0, 0])
    depth = pyramid[-1].shape[0]
    ramp = torch.linspace(1.0, 0.0, depth, dtype=toughness.dtype, device=toughness.device)
    u = ramp.view(-1, 1, 1).expand_as(pyramid[-1]).clone()             # start undecided
    for level, steps in zip(reversed(range(levels)), iterations):
        u = _solve(pyramid[level], scale, u, steps)
        if level > 0:
            u = F.interpolate(u[None, None], scale_factor=2, mode="trilinear", align_corners=False)[0, 0]
            u[0], u[-1] = 1.0, 0.0
    return u


def surface_height(u: torch.Tensor) -> torch.Tensor:
    """Height of the break in voxels above the bottom layer, (H, W), from its field."""
    return u.sum(0) - 0.5


def height_field_energy(height: torch.Tensor, toughness: torch.Tensor, anisotropy=(1.0, 1.0, 1.0)) -> float:
    """Cost of the surface z = ``height`` (H, W), measured from its own slopes rather than from a field.

    Each pixel's piece of surface has area sqrt(1 + slope^2) and pays the
    toughness at its height.  This is independent of the solver, so it checks
    the solver's answer: a good break costs less than any flat one.
    """
    ax, ay, az = anisotropy
    depth = toughness.shape[0]
    index = (height - 0.5).clamp(0.0, depth - 1.0)          # a break between layers k and k+1 pays layer k
    below = index.floor().long().clamp(max=depth - 2)
    t = index - below
    at_surface = (torch.gather(toughness, 0, below[None])[0] * (1.0 - t)
                  + torch.gather(toughness, 0, below[None] + 1)[0] * t)
    slope_x = (torch.roll(height, -1, 1) - torch.roll(height, 1, 1)) * 0.5
    slope_y = (torch.roll(height, -1, 0) - torch.roll(height, 1, 0)) * 0.5
    return float((at_surface * torch.sqrt(az * az + (ax * slope_x) ** 2 + (ay * slope_y) ** 2)).sum())


def break_surface(toughness: torch.Tensor, anisotropy=(1.0, 1.0, 1.0), iterations=(600, 300, 150)) -> torch.Tensor:
    """Height (H, W), in voxels, of the least-cost break through a slab of ``toughness`` (D, H, W)."""
    return surface_height(break_field(toughness, anisotropy, iterations))


def graph_field(height: torch.Tensor, depth: int) -> torch.Tensor:
    """The field (D, H, W) of the surface z = ``height`` (H, W): 1 below it, 0 above, with ``surface_height`` as its inverse.

    With ``surface_energy`` it scores any height field by the solver's own measure.
    """
    layers = torch.arange(depth, dtype=height.dtype, device=height.device).view(-1, 1, 1)
    return (height[None] + 0.5 - layers).clamp(0.0, 1.0)


def break_surface_open(toughness: torch.Tensor, anisotropy=(1.0, 1.0, 1.0), iterations=(600, 300, 150)) -> torch.Tensor:
    """``break_surface`` for a slab whose sides do not wrap around, such as the slab under one cut face.

    The slab is mirrored in x and y, which makes it wrap, and the answer for
    the original part is returned.
    """
    mirrored = torch.cat([toughness, toughness.flip(2)], 2)
    mirrored = torch.cat([mirrored, mirrored.flip(1)], 1)
    height, width = toughness.shape[1:]
    return break_surface(mirrored, anisotropy, iterations)[:height, :width]
