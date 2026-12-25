"""Random-access region generation."""
import numpy as np
import torch

from .color import apply_transform
from .flow import flow_field
from .model import composite
from .noise import build_input, cell_field, cells_gain, joint_distance, layout_noise, noise_field, param_lattice_field, streak_field

STAGE_NOISE_LEVEL = 600            # noise_field level of stage s's white noise is STAGE_NOISE_LEVEL + s


def stage_inputs(model, seed, ax0, ay0, ax1, ay1, params=None, device=None, flow=None):
    """For the stage-0 input window [ax0, ax1) x [ay0, ay1): the extra channels of each later stage over the window
    `model.stage_windows` gives, at that stage's resolution: the parametric lattice (`cfg.plattice_stages`) and
    `cfg.noise_stages` channels of hashed white noise, one value per cell of that stage.  Each is a pure function of
    absolute coordinates, so any window is a crop of a larger one.  [] for a model without per-stage inputs."""
    cfg, out = model.cfg, []
    if not model.inject:
        return out
    for s, ((x0, x1), (y0, y1)) in enumerate(zip(model.stage_windows(ax0, ax1), model.stage_windows(ay0, ay1)), start=1):
        parts = []
        if cfg.plattice_stages:
            parts.append(param_lattice_field(seed, x0, y0, x1 - x0, y1 - y0, params, stride=model.stride >> s))
        if cfg.noise_stages:
            nf = noise_field(seed, x0, y0, x1 - x0, y1 - y0, cfg.noise_stages, level=STAGE_NOISE_LEVEL + s)
            if flow is not None and len(flow) > 5 and float(flow[5]) != 1.0:
                nf = nf * float(flow[5])          # per-texture gain of the fine noise (flow.py)
            parts.append(nf)
        if cfg.cells:
            cf = cell_field(seed, x0, y0, x1 - x0, y1 - y0, cfg.cells, stride=model.stride >> s, full=False)
            parts.append(cf * cells_gain(flow) if cells_gain(flow) != 1.0 else cf)
        if cfg.streaks:
            parts.append(streak_field(seed, x0, y0, x1 - x0, y1 - y0, level=s))
        if cfg.flow:
            parts.append(flow_field(seed, x0, y0, x1 - x0, y1 - y0, flow, step=model.stride >> s))
        t = torch.cat(parts, dim=0)
        out.append(t if device is None else t.to(device))
    return out


stage_lattice_inputs = stage_inputs        # older name


@torch.no_grad()
def generate_region_float(model, seed, x0, y0, w, h, device="cpu", code=None, lattice_params=None, color=None, flow_params=None):
    """Float output (out_ch, h, w) in [0, 1] for pixels [x0, x0+w) x [y0, y0+h).

    Hashes the noise for the region plus the exact halo, runs the network once,
    and crops.  Cost depends on (w, h) and the fixed halo, never on (x0, y0).
    A model with a parametric lattice needs `lattice_params` of the texture (see `pitch.lattice_params`).
    `color` = (A, b): a per-texture colour correction applied to RGB (see `color.color_transform`).
    A model with flow inputs (`cfg.flow`, `cfg.flow_dir`) needs `flow_params` of the texture (see `flow.py`).
    """
    cfg = model.cfg
    if (cfg.flow or cfg.flow_dir) and flow_params is None:
        raise ValueError("this model has flow inputs: pass flow_params (texsynth.flow)")
    if cfg.plattice and lattice_params is None:
        raise ValueError("this model has a parametric lattice: pass lattice_params (texsynth.pitch.lattice_params)")
    ax0, ax1 = model.in_range(x0, x0 + w)
    ay0, ay1 = model.in_range(y0, y0 + h)
    z = build_input(cfg.noise_ch, cfg.coarse, seed, ax0, ay0, ax1 - ax0, ay1 - ay0,
                    lattice=cfg.lattice, device=device,
                    plattice=lattice_params if cfg.plattice else None, cells=cfg.cells, stride=model.stride,
                    flow=flow_params, flow_dir=cfg.flow_dir, flow_ch=cfg.flow).to(device)
    extra = {}
    if cfg.layout_ch:
        lx0, lx1, sx = model.layout_range(ax0, ax1)
        ly0, ly1, sy = model.layout_range(ay0, ay1)
        extra = dict(zl=layout_noise(seed, lx0, ly0, lx1 - lx0, ly1 - ly0, cfg.layout_noise)[None].to(device), lay=(sx, sy))
    if model.inject:
        extra["stages"] = [p[None].to(device) for p in stage_inputs(model, seed, ax0, ay0, ax1, ay1, lattice_params, flow=flow_params)]
    if cfg.joint_mask:
        extra["layers"] = True
    out = model(z[None], None if code is None else code.to(device).reshape(1, -1), **extra)[0]
    ox0, ox1 = model.out_range(ax0, ax1)
    oy0, oy1 = model.out_range(ay0, ay1)
    assert ox0 <= x0 and x0 + w <= ox1 and oy0 <= y0 and y0 + h <= oy1
    out = out[:, y0 - oy0:y0 - oy0 + h, x0 - ox0:x0 - ox0 + w]
    if cfg.joint_mask:
        dist = torch.from_numpy(joint_distance(seed, x0, y0, w, h, lattice_params)).to(out)
        out = composite(out[None], dist[None, None], cfg.out_ch)[0]
    if color is not None:
        out = torch.cat([apply_transform(out[:3], *color), out[3:]], dim=0)
    return out.cpu()


def quantize(x):
    """float [0,1] (C,H,W) -> uint8 (H,W,C).  8-bit output reduces float drift."""
    return (x.clamp(0, 1) * 255.0 + 0.5).floor().to(torch.uint8).permute(1, 2, 0).numpy()


def generate_region(model, seed, x0, y0, w, h, tile=512, device="cpu", code=None, lattice_params=None, color=None, flow_params=None):
    """uint8 (h, w, out_ch).  Large regions are produced in `tile`-sized pieces; since
    pieces are independent and exact, the stitched result equals a single-shot render."""
    model = model.to(device).eval()
    out = np.empty((h, w, model.cfg.out_ch), np.uint8)
    for ty in range(0, h, tile):
        for tx in range(0, w, tile):
            tw, th = min(tile, w - tx), min(tile, h - ty)
            f = generate_region_float(model, seed, x0 + tx, y0 + ty, tw, th, device=device, code=code,
                                     lattice_params=lattice_params, color=color, flow_params=flow_params)
            out[ty:ty + th, tx:tx + tw] = quantize(f)
    return out
