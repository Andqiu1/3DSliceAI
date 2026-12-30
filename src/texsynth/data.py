"""Exemplar loading and random crop sampling.

The exemplars are stored as ``assets/materials/<material>_<kind>.png`` where ``kind`` is
``diff`` (color), ``disp`` (height) or ``nor`` (OpenGL normal map).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"
MAP_KINDS = ("diff", "disp", "nor")

_FULL_RANGE = {np.dtype(np.uint8): 255.0, np.dtype(np.uint16): 65535.0}


def list_materials(root: Path | str = ASSETS_DIR) -> list[str]:
    """Return the names of materials that have a color map, sorted."""
    return sorted(p.name.removesuffix("_diff.png") for p in (Path(root) / "materials").glob("*_diff.png"))


def map_path(material: str, kind: str = "diff", root: Path | str = ASSETS_DIR) -> Path:
    """Return the path of one map of one material."""
    if kind not in MAP_KINDS:
        raise ValueError(f"unknown map kind {kind!r}, expected one of {MAP_KINDS}")
    return Path(root) / "materials" / f"{material}_{kind}.png"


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
        mode = im.mode
    if mode == "I":                      # 16-bit grayscale, which older Pillow versions decode to int32
        full_range = 65535.0
    elif pixels.dtype in _FULL_RANGE:
        full_range = _FULL_RANGE[pixels.dtype]
    else:
        raise ValueError(f"{path}: unsupported pixel type {pixels.dtype}")
    tensor = torch.from_numpy(pixels.astype(np.float32) / full_range)
    if tensor.ndim == 2:
        return tensor.unsqueeze(0)
    return tensor.permute(2, 0, 1).contiguous()


def load_color(material: str, root: Path | str = ASSETS_DIR) -> torch.Tensor:
    """A material's color map alone, (3, H, W): what ``load_color_and_height`` gives in channels 0 to 2, without
    decoding the height map."""
    return load_exemplar(map_path(material, "diff", root))


def stretch_to_unit(
    height: torch.Tensor, low: float = 0.01, high: float = 0.99
) -> tuple[torch.Tensor, tuple[float, float]]:
    """Rescale a height map so its ``low`` to ``high`` quantile range fills [0, 1].

    Stored height maps often use a narrow band of the pixel range.  Stretching
    gives the network the whole output range to work with.  Returns the
    rescaled map, clamped to [0, 1], and the ``(lo, hi)`` values of the
    original map that were sent to 0 and 1.
    """
    lo, hi = (float(v) for v in np.quantile(height.numpy(), [low, high]))
    if hi <= lo:
        raise ValueError("height map is constant, nothing to stretch")
    return ((height - lo) / (hi - lo)).clamp(0.0, 1.0), (lo, hi)


def load_color_and_height(
    material: str, root: Path | str = ASSETS_DIR
) -> tuple[torch.Tensor, tuple[float, float]]:
    """Load a material's color and height maps as one (4, H, W) tensor.

    Channels 0 to 2 are color and channel 3 is the height stretched by
    ``stretch_to_unit``.  Also returns the height range that was stretched.
    The two maps are pixel-aligned, so a crop of the stack is an aligned pair.
    """
    color = load_exemplar(map_path(material, "diff", root))
    height, height_range = stretch_to_unit(load_exemplar(map_path(material, "disp", root)))
    if color.shape[0] != 3 or height.shape[0] != 1 or color.shape[1:] != height.shape[1:]:
        raise ValueError(f"{material}: expected RGB color and one-channel height of the same size, "
                         f"got {tuple(color.shape)} and {tuple(height.shape)}")
    return torch.cat([color, height]), height_range


def has_end_grain(material: str, root: Path | str = ASSETS_DIR) -> bool:
    """True if scripts/train/make_fracture_maps.py made an end-grain face for this material (wood)."""
    return (Path(root) / "fracture" / f"{material}_end_diff.png").is_file()


def load_color_and_break(
    material: str, root: Path | str = ASSETS_DIR, end_grain: bool = False
) -> tuple[torch.Tensor, float]:
    """Load a material's color with its simulated break height as one (4, H, W) tensor.

    The break height comes from scripts/train/make_fracture_maps.py (a fracture
    model, not a photo) and is pixel-aligned with the photographed color.
    With ``end_grain`` the color is the end-grain face that script built for
    wood, with its own break.  Also returns how many voxels of depth a height
    value of 1 stands for, which is the same for both faces of a material.
    """
    folder = Path(root) / "fracture"
    name = f"{material}_end" if end_grain else material
    index_path = folder / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"{index_path} is missing: run scripts/train/make_fracture_maps.py first")
    voxels = float(json.loads(index_path.read_text(encoding="utf-8"))[name]["voxels_per_unit"])
    color = load_exemplar(folder / f"{name}_diff.png" if end_grain else map_path(material, "diff", root))
    height = load_exemplar(folder / f"{name}_frac.png")
    if color.shape[0] != 3 or height.shape[0] != 1 or color.shape[1:] != height.shape[1:]:
        raise ValueError(f"{name}: expected RGB color and one-channel break height of the same size, "
                         f"got {tuple(color.shape)} and {tuple(height.shape)}")
    return torch.cat([color, height]), voxels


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
