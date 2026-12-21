"""Diffuse, displacement and normal maps of any region, from a model with a height channel (out_ch = 4).

The generator outputs colour (channels 0-2) and height (channel 3) together, so the two stay aligned.  Normals are
never predicted: they are the slope of the generated height (`normals.normals_from_height`), so they cannot
disagree with it.  The slope at a pixel uses its neighbours, so the height is generated for the region grown by
one pixel on every side; height is a crop-exact function of absolute coordinates, so the normals are too, and
overlapping regions agree on all three maps.

Height is in the units the model was trained in: each exemplar's height map stretched so its 1 %-99 % range
fills [0, 1] (`data.stretch_to_unit`).  `normal_strength` says how many pixels of relief a height of 1 stands for;
`fit_strength` finds it from an exemplar's own height and normal maps, and DEFAULT_STRENGTH is used without one.
"""
import numpy as np
import torch

from .data import stretch_to_unit
from .normals import encode_normals, fit_normal_strength, normals_from_height
from .region import generate_region_float, quantize

DEFAULT_STRENGTH = 8.0           # px of relief per unit of stretched height: about the median fitted on Poly Haven exemplars
# `estimate_strength`: normals as steep as the photo's shading suggests.  Fitted on the 18 exemplars with a normal map
# made from their height map: off by a factor of about 1.9 (leave-one-out), against 2.5 for DEFAULT_STRENGTH.
SHADING_K = 4.53


def generate_maps(model, seed, x0, y0, w, h, device="cpu", code=None, lattice_params=None, color=None,
                  normal_strength=DEFAULT_STRENGTH, tile=512):
    """{"diffuse": uint8 (h, w, 3), "height": uint16 (h, w), "normal": uint8 (h, w, 3) OpenGL} for pixels
    [x0, x0+w) x [y0, y0+h).  Large regions are made in tiles; each tile is exact, so the result equals one shot.
    `color` is the per-texture colour correction of `color.color_transform` (diffuse only)."""
    if model.cfg.out_ch < 4:
        raise ValueError("this model has no height channel (out_ch = 3); train it with --height")
    model = model.to(device).eval()
    diffuse = np.empty((h, w, 3), np.uint8)
    height = np.empty((h, w), np.uint16)
    normal = np.empty((h, w, 3), np.uint8)
    for ty in range(0, h, tile):
        for tx in range(0, w, tile):
            tw, th = min(tile, w - tx), min(tile, h - ty)
            f = generate_region_float(model, seed, x0 + tx - 1, y0 + ty - 1, tw + 2, th + 2, device=device, code=code,
                                      lattice_params=lattice_params, color=color)
            diffuse[ty:ty + th, tx:tx + tw] = quantize(f[:3, 1:-1, 1:-1])
            hf = f[3].double()
            height[ty:ty + th, tx:tx + tw] = (hf[1:-1, 1:-1].clamp(0, 1) * 65535.0 + 0.5).floor().to(torch.int32).numpy().astype(np.uint16)
            n = encode_normals(normals_from_height(hf, normal_strength))
            normal[ty:ty + th, tx:tx + tw] = (n.permute(1, 2, 0) * 255.0 + 0.5).floor().clamp(0, 255).to(torch.uint8).numpy()
    return {"diffuse": diffuse, "height": height, "normal": normal}


def load_height(path):
    """A stored height map as (H, W) float32 in [0, 1] of its pixel range: 16-bit greyscale, or 8-bit grey stored as
    L, RGB or RGBA (Poly Haven ships all of these; the channels are equal, the first one is used)."""
    from PIL import Image
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.ndim == 3:
        a = a[..., 0]
    full = 65535.0 if a.dtype in (np.uint16, np.int32) else 255.0
    return a.astype(np.float32) / full


def exemplar_height(disp):
    """An exemplar's height map (H, W) float in [0, 1] as the model sees it: stretched to its 1 %-99 % range."""
    return stretch_to_unit(torch.as_tensor(np.asarray(disp, np.float32)))[0].double()


def fit_strength(disp, normal_map):
    """Normal strength for an exemplar: `disp` its height map (H, W) as stored (any scale), `normal_map` its OpenGL
    normal map (H, W, 3) uint8 or float in [0, 1]."""
    nm = np.asarray(normal_map)
    nm = nm.astype(np.float64) / 255.0 if nm.dtype == np.uint8 else nm.astype(np.float64)
    return fit_normal_strength(exemplar_height(disp), torch.from_numpy(nm).permute(2, 0, 1))


def lit(diffuse, normal, light=(0.5, 0.5, 0.7), ambient=0.25):
    """Simple Lambert render for checking maps by eye: diffuse (H, W, 3) uint8 lit by a directional light through
    the OpenGL normal map (H, W, 3) uint8.  Returns uint8 (H, W, 3)."""
    L = np.asarray(light, np.float64); L = L / np.linalg.norm(L)
    n = normal.astype(np.float64) / 255.0 * 2.0 - 1.0
    shade = ambient + (1 - ambient) * np.clip((n * L).sum(axis=2), 0, 1)
    return np.clip(diffuse.astype(np.float64) * shade[..., None] * 1.3, 0, 255).astype(np.uint8)


def _mean_slope(a):
    a = np.asarray(a, np.float64)
    return np.abs(np.diff(a, axis=0)).mean() + np.abs(np.diff(a, axis=1)).mean()


def estimate_strength(rgb, height):
    """Normal strength for a texture with no normal map, from its colour (H, W, 3, uint8 or float in [0, 1]) and its
    stretched height (H, W, any size): the steepness of the relief that would explain the brightness changes of the
    photo, SHADING_K * mean luminance slope / mean height slope.  A photo shows how rough its surface is in its
    shading, which the height map alone (stretched to [0, 1]) no longer says.  Pass the texture's photo and a FIXED
    region of generated height (`texture_strength`), never the region being drawn, or tiles would get different
    normals and show seams."""
    c = np.asarray(rgb)
    c = c.astype(np.float64) / 255.0 if c.dtype == np.uint8 else c.astype(np.float64)
    lum = c[..., 0] * 0.299 + c[..., 1] * 0.587 + c[..., 2] * 0.114
    return float(SHADING_K * _mean_slope(lum) / max(_mean_slope(height), 1e-6))


def texture_strength(model, seed, rgb=None, device="cpu", code=None, lattice_params=None, color=None):
    """`estimate_strength` for one texture, from the generated maps of the fixed sample region of `color.py`
    (STATS_ORIGIN, STATS_SIZE) and from `rgb`, the texture's photo, or else the generated colour there.  The same
    for every region drawn, so normals stay seamless."""
    from .color import STATS_ORIGIN, STATS_SIZE
    f = generate_region_float(model, seed, STATS_ORIGIN, STATS_ORIGIN, STATS_SIZE, STATS_SIZE, device=device,
                              code=code, lattice_params=lattice_params, color=color)
    photo = f[:3].permute(1, 2, 0).clamp(0, 1).numpy() if rgb is None else rgb
    return estimate_strength(photo, f[3].clamp(0, 1).numpy())
