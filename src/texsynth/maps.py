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
                  normal_strength=DEFAULT_STRENGTH, height_transform=None, tile=512, flow_params=None):
    """{"diffuse": uint8 (h, w, 3), "height": uint16 (h, w), "normal": uint8 (h, w, 3) OpenGL} for pixels
    [x0, x0+w) x [y0, y0+h).  Large regions are made in tiles; each tile is exact, so the result equals one shot.
    `color` is the per-texture colour correction of `color.color_transform` (diffuse only).  `height_transform`
    (a, b) maps the generated height h to a * h + b before the height and normals are made (see `normal_guide`)."""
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
                                      lattice_params=lattice_params, color=color, flow_params=flow_params)
            diffuse[ty:ty + th, tx:tx + tw] = quantize(f[:3, 1:-1, 1:-1])
            hf = f[3].double()
            if height_transform is not None:
                hf = height_transform[0] * hf + height_transform[1]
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


def texture_strength(model, seed, rgb=None, device="cpu", code=None, lattice_params=None, color=None, flow_params=None):
    """`estimate_strength` for one texture, from the generated maps of the fixed sample region of `color.py`
    (STATS_ORIGIN, STATS_SIZE) and from `rgb`, the texture's photo, or else the generated colour there.  The same
    for every region drawn, so normals stay seamless."""
    from .color import STATS_ORIGIN, STATS_SIZE
    f = generate_region_float(model, seed, STATS_ORIGIN, STATS_ORIGIN, STATS_SIZE, STATS_SIZE, device=device,
                              code=code, lattice_params=lattice_params, color=color, flow_params=flow_params)
    photo = f[:3].permute(1, 2, 0).clamp(0, 1).numpy() if rgb is None else rgb
    return estimate_strength(photo, f[3].clamp(0, 1).numpy())


# ---- An example normal map as a guide --------------------------------------------------------------------------
# A texture often comes as colour + normal map, with no height map.  The normal map holds the relief's slopes, so the
# height can be rebuilt from it (`height_from_normal`) and used three ways: to fit the texture's code to colour AND
# height (`texsynth.fit.fit_code`), to turn the generated relief the right way up under the colours, and to make the
# generated normals as steep as the example's (`normal_guide`).  All three give constants for the whole texture,
# measured on the fixed sample region, so every region gets the same treatment and seams stay exact.

def height_from_normal(normal_map, min_z=0.05):
    """Height (H, W) float64, in pixels, whose slopes best match an OpenGL normal map (H, W, 3) uint8 or float in
    [0, 1], up to a constant (the mean is 0).  Least squares in the Fourier domain (Frankot-Chellappa), with the
    central difference of `normals._slopes`, so `normals_from_height(h, 1)` gives the map back.  The map is taken
    as tileable, as texture normal maps are; on a map that is not, the edges bend slightly."""
    nm = np.asarray(normal_map)
    nm = nm.astype(np.float64) / 255.0 if nm.dtype == np.uint8 else nm.astype(np.float64)
    n = nm[..., :3] * 2.0 - 1.0
    z = np.maximum(n[..., 2], min_z)
    right, up = -n[..., 0] / z, -n[..., 1] / z           # height change per pixel to the right and upward
    H, W = right.shape
    sx = np.sin(2 * np.pi * np.fft.fftfreq(W))[None, :]   # central difference along x: i sin(wx)
    sy = np.sin(2 * np.pi * np.fft.fftfreq(H))[:, None]   # along rows (downward); "up" is minus that
    P, Q = np.fft.fft2(right), np.fft.fft2(-up)
    den = sx ** 2 + sy ** 2
    num = -1j * (sx * P + sy * Q)
    Z = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
    return np.real(np.fft.ifft2(Z))


def normal_tilt(normal_map):
    """Mean angle (degrees) from straight up of an OpenGL normal map (H, W, 3) uint8 or float in [0, 1]."""
    nm = np.asarray(normal_map)
    nz = (nm[..., 2].astype(np.float64) / 255.0 if nm.dtype == np.uint8 else nm[..., 2].astype(np.float64)) * 2 - 1
    return float(np.degrees(np.arccos(np.clip(nz, -1, 1))).mean())


def strength_for_tilt(height, tilt):
    """Normal strength at which the normals of `height` (H, W) lean `tilt` degrees from straight up on average."""
    from .normals import _slopes
    r, u = _slopes(torch.as_tensor(np.asarray(height, np.float64)))
    g = torch.sqrt(r * r + u * u)
    lo, hi = 1e-3, 1e5                                     # mean atan(s * |slope|) grows with s: bisect in log s
    for _ in range(60):
        mid = float(np.sqrt(lo * hi))
        if float(torch.rad2deg(torch.atan(mid * g)).mean()) < tilt:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def resize_height(height, shape):
    """A height map (H, W) resampled (bilinear) to `shape` (H', W'); unchanged if it already has that shape."""
    h = np.asarray(height, np.float32)
    if h.shape == tuple(shape):
        return h
    from PIL import Image
    return np.asarray(Image.fromarray(h, mode="F").resize((shape[1], shape[0]), Image.BILINEAR), np.float32)


def _pooled_corr(rgb, height, pool=4):
    """Correlation of luminance and height after `pool` x `pool` averaging (does the bright part stand high?)."""
    c = np.asarray(rgb, np.float64)
    c = c / 255.0 if c.max() > 1.5 else c
    lum = c[..., 0] * 0.299 + c[..., 1] * 0.587 + c[..., 2] * 0.114
    h = np.asarray(height, np.float64)
    H, W = (h.shape[0] // pool) * pool, (h.shape[1] // pool) * pool
    p = lambda a: a[:H, :W].reshape(H // pool, pool, W // pool, pool).mean(axis=(1, 3)).ravel()
    a, b = p(lum), p(h)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def normal_guide(model, seed, rgb, normal_map, height=None, device="cpu", code=None, lattice_params=None, color=None,
                 min_r=0.1, flow_params=None):
    """How to draw a texture whose example normal map (and colour photo `rgb`, or None) is known.  `height` is the example's
    own height map if there is one; otherwise it is rebuilt from the normal map.  Returns a dict:
      height_transform  (a, b): generated height h becomes a * h + b.  Its mean and spread match the example's
                        height (stretched to its 1-99 % range, as in training), and a < 0 flips the relief when the
                        generated relief stands the wrong way under the colours (bright parts low where the
                        example's are high, or the reverse; only when both correlations are clear, |r| >= min_r,
                        and never without `rgb`).
      strength          normal strength at which the generated normals lean as far from straight up, on average,
                        as the example's.
      flipped, r_example, r_generated, tilt_example: what was decided and why.
    Pass the result's height_transform and strength to `generate_maps`."""
    from .color import STATS_ORIGIN, STATS_SIZE
    ex_h = exemplar_height(height_from_normal(normal_map) if height is None else height).numpy()
    f = generate_region_float(model, seed, STATS_ORIGIN, STATS_ORIGIN, STATS_SIZE, STATS_SIZE, device=device,
                              code=code, lattice_params=lattice_params, color=color, flow_params=flow_params)
    gh = f[3].double().numpy()
    r_gen = _pooled_corr(f[:3].permute(1, 2, 0).clamp(0, 1).numpy(), gh)
    r_ex = 0.0 if rgb is None else _pooled_corr(rgb, resize_height(ex_h, np.asarray(rgb).shape[:2]))
    flip = abs(r_ex) >= min_r and abs(r_gen) >= min_r and np.sign(r_ex) != np.sign(r_gen)
    a = (-1.0 if flip else 1.0) * ex_h.std() / max(gh.std(), 1e-6)
    b = ex_h.mean() - a * gh.mean()
    t = normal_tilt(normal_map)
    return {"height_transform": (float(a), float(b)), "strength": strength_for_tilt(a * gh + b, t),
            "flipped": bool(flip), "r_example": r_ex, "r_generated": r_gen, "tilt_example": t}
