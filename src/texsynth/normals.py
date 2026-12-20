"""Normal maps computed from height.

The generator never predicts normals.  They are the slope of the height, so the
normal map and the height cannot disagree.  The convention is the one the
exemplar normal maps use (OpenGL): red is +X to the right, green is +Y up,
blue points out of the surface, each stored as ``value * 0.5 + 0.5``.

A central difference reaches one pixel to each side, so the result is one pixel
smaller on every edge than the height it came from.  To get normals for a
region, generate the height for the region grown by one pixel.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _slopes(height: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Central differences of (..., H, W): height change per pixel to the right and upward."""
    right = (height[..., 1:-1, 2:] - height[..., 1:-1, :-2]) * 0.5
    up = (height[..., :-2, 1:-1] - height[..., 2:, 1:-1]) * 0.5         # image rows run downward
    return right, up


def normals_from_height(height: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    """Unit normals (..., 3, H-2, W-2) of a height field (..., H, W).

    ``strength`` is the height, in pixels, that a height value of 1 stands for.
    """
    right, up = _slopes(height)
    normal = torch.stack([-strength * right, -strength * up, torch.ones_like(right)], dim=-3)
    return F.normalize(normal, dim=-3)


def encode_normals(normals: torch.Tensor) -> torch.Tensor:
    """Unit normals -> normal-map colors in [0, 1]."""
    return normals * 0.5 + 0.5


def decode_normals(normal_map: torch.Tensor) -> torch.Tensor:
    """Normal-map colors in [0, 1], shape (..., 3, H, W) -> unit normals."""
    return F.normalize(normal_map * 2.0 - 1.0, dim=-3)


def fit_normal_strength(height: torch.Tensor, normal_map: torch.Tensor) -> float:
    """Strength at which normals computed from ``height`` best match ``normal_map``.

    ``height`` is (H, W) and ``normal_map`` is (3, H, W) in [0, 1].  The slopes
    a normal map encodes are ``-x/z`` and ``-y/z``; the least-squares strength
    is the one scale that maps the height's slopes onto them.
    """
    target = decode_normals(normal_map)[..., 1:-1, 1:-1]
    z = target[2].clamp(min=0.05)
    right, up = _slopes(height)
    return float(((-target[0] / z) * right + (-target[1] / z) * up).sum() / (right * right + up * up).sum())


def angle_between(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Angle in degrees between two fields of unit normals with shape (..., 3, H, W)."""
    return torch.rad2deg(torch.acos((a * b).sum(dim=-3).clamp(-1.0, 1.0)))


def normal_map_uint8(height: np.ndarray, strength: float) -> np.ndarray:
    """uint8 normal map (H-2, W-2, 3) from a uint16 or float height image (H, W).

    A uint16 image is read as 0..65535 standing for 0..1.
    """
    scale = 65535.0 if height.dtype == np.uint16 else 1.0
    normals = normals_from_height(torch.from_numpy(height.astype(np.float64) / scale), strength)
    return (encode_normals(normals).permute(1, 2, 0) * 255.0 + 0.5).floor().clamp(0, 255).to(torch.uint8).numpy()


def flip_normals(normal_map: np.ndarray) -> np.ndarray:
    """Normal map of the same surface seen from its other side, in the same pixel grid.

    The two halves of a cut share one surface.  Seen from the far side its
    slopes are reversed, so red and green mirror around the middle value.
    """
    flipped = normal_map.copy()
    flipped[..., :2] = 255 - flipped[..., :2]
    return flipped
