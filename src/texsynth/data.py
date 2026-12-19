"""Exemplar loading and random crop sampling.

Assets are stored flat as ``assets/<material>_<kind>.png`` where ``kind`` is
``diff`` (color), ``disp`` (height) or ``nor`` (OpenGL normal map).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"
MAP_KINDS = ("diff", "disp", "nor")

_FULL_RANGE = {np.dtype(np.uint8): 255.0, np.dtype(np.uint16): 65535.0}


def list_materials(root: Path | str = ASSETS_DIR) -> list[str]:
    """Return the names of materials that have a color map, sorted."""
    return sorted(p.name.removesuffix("_diff.png") for p in Path(root).glob("*_diff.png"))


def map_path(material: str, kind: str = "diff", root: Path | str = ASSETS_DIR) -> Path:
    """Return the path of one map of one material."""
    if kind not in MAP_KINDS:
        raise ValueError(f"unknown map kind {kind!r}, expected one of {MAP_KINDS}")
    return Path(root) / f"{material}_{kind}.png"


def load_exemplar(path: Path | str) -> torch.Tensor:
    """Load an image as a float32 tensor of shape (C, H, W) with values in [0, 1].

    Values are divided by the full range of the pixel type (255 or 65535), not
    by the image's own min and max, so a low-contrast height map stays
    low-contrast.

    Pillow decodes 16-bit RGB PNGs (the normal maps) to 8 bits per channel, so
    those load at 8-bit precision. 16-bit grayscale (the height maps) keeps
    its full precision.
    """
    with Image.open(path) as im:
        pixels = np.asarray(im)
    if pixels.dtype not in _FULL_RANGE:
        raise ValueError(f"{path}: unsupported pixel type {pixels.dtype}")
    tensor = torch.from_numpy(pixels.astype(np.float32) / _FULL_RANGE[pixels.dtype])
    if tensor.ndim == 2:
        return tensor.unsqueeze(0)
    return tensor.permute(2, 0, 1).contiguous()


def random_crops(
    exemplar: torch.Tensor,
    size: int,
    count: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample ``count`` random ``size`` x ``size`` crops as a (count, C, size, size) tensor."""
    _, height, width = exemplar.shape
    if size > height or size > width:
        raise ValueError(f"crop size {size} exceeds exemplar size {height}x{width}")
    ys = torch.randint(0, height - size + 1, (count,), generator=generator).tolist()
    xs = torch.randint(0, width - size + 1, (count,), generator=generator).tolist()
    return torch.stack([exemplar[:, y : y + size, x : x + size] for y, x in zip(ys, xs)])
