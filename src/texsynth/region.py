"""Random-access region generation."""
import numpy as np
import torch

from .noise import build_input, layout_noise


@torch.no_grad()
def generate_region_float(model, seed, x0, y0, w, h, device="cpu", code=None):
    """Float output (out_ch, h, w) in [0, 1] for pixels [x0, x0+w) x [y0, y0+h).

    Hashes the noise for the region plus the exact halo, runs the network once,
    and crops.  Cost depends on (w, h) and the fixed halo, never on (x0, y0).
    """
    cfg = model.cfg
    ax0, ax1 = model.in_range(x0, x0 + w)
    ay0, ay1 = model.in_range(y0, y0 + h)
    z = build_input(cfg.noise_ch, cfg.coarse, seed, ax0, ay0, ax1 - ax0, ay1 - ay0,
                    lattice=cfg.lattice, device=device).to(device)
    extra = {}
    if cfg.layout_ch:
        lx0, lx1, sx = model.layout_range(ax0, ax1)
        ly0, ly1, sy = model.layout_range(ay0, ay1)
        extra = dict(zl=layout_noise(seed, lx0, ly0, lx1 - lx0, ly1 - ly0, cfg.layout_noise)[None].to(device), lay=(sx, sy))
    out = model(z[None], None if code is None else code.to(device).reshape(1, -1), **extra)[0]
    ox0, ox1 = model.out_range(ax0, ax1)
    oy0, oy1 = model.out_range(ay0, ay1)
    assert ox0 <= x0 and x0 + w <= ox1 and oy0 <= y0 and y0 + h <= oy1
    return out[:, y0 - oy0:y0 - oy0 + h, x0 - ox0:x0 - ox0 + w].cpu()


def quantize(x):
    """float [0,1] (C,H,W) -> uint8 (H,W,C).  8-bit output reduces float drift."""
    return (x.clamp(0, 1) * 255.0 + 0.5).floor().to(torch.uint8).permute(1, 2, 0).numpy()


def generate_region(model, seed, x0, y0, w, h, tile=512, device="cpu", code=None):
    """uint8 (h, w, out_ch).  Large regions are produced in `tile`-sized pieces; since
    pieces are independent and exact, the stitched result equals a single-shot render."""
    model = model.to(device).eval()
    out = np.empty((h, w, model.cfg.out_ch), np.uint8)
    for ty in range(0, h, tile):
        for tx in range(0, w, tile):
            tw, th = min(tile, w - tx), min(tile, h - ty)
            f = generate_region_float(model, seed, x0 + tx, y0 + ty, tw, th, device=device, code=code)
            out[ty:ty + th, tx:tx + tw] = quantize(f)
    return out
