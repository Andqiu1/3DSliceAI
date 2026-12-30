"""Refine one texture's code with the generator frozen, from its colour photo and, if known, its height.

The encoder's code is a guess from colour alone.  When the texture's relief is also known (its height map, or the
height rebuilt from its normal map by `maps.height_from_normal`), a few hundred steps of gradient descent on the code
alone, with the training losses on colour and height, bring the generated relief closer to it: fine relief the
encoder missed, the spread of the heights, which parts stand high.  Only the code changes, and a code is one
constant per texture, so seams and determinism are untouched.
"""
import random

import numpy as np
import torch

from .loss import (VGGSlicedLoss, autocorr_loss, color_height_loss, color_stats_loss, patchiness_loss, slope_loss,
                   spectrum_loss)
from .noise import build_input
from .region import stage_inputs

ALIGN = 8        # as in scripts/train/train.py: a random 0-7 px offset, so VGG's pooling grid is not locked to the lattice


def _noise_batch(model, seed, bs, patch, rng, device, lattice_params, flow_params=None):
    """Input windows (and per-stage inputs) for `bs` output patches at random far-apart positions aligned to the
    stride.  Returns (z, crop, stages)."""
    ax0, ax1 = model.in_range(0, patch)
    ox0, _ = model.out_range(ax0, ax1)
    zs, st = [], []
    for _ in range(bs):
        x0 = rng.randint(-2**38, 2**38) + ax0
        y0 = rng.randint(-2**38, 2**38) + ax0
        zs.append(build_input(model.cfg.noise_ch, model.cfg.coarse, seed, x0, y0, ax1 - ax0, ax1 - ax0,
                              lattice=model.cfg.lattice, device=device, plattice=lattice_params,
                              cells=model.cfg.cells, stride=model.stride, flow=flow_params,
                              flow_dir=model.cfg.flow_dir, flow_ch=model.cfg.flow))
        if model.inject:
            st.append(stage_inputs(model, seed, x0, y0, x0 + ax1 - ax0, y0 + ax1 - ax0, lattice_params, flow=flow_params))
    stages = [torch.stack(level).to(device) for level in zip(*st)] if st else None
    return torch.stack(zs).to(device), -ox0, stages


def fit_code(model, seed, code0, rgb, height=None, lattice_params=None, steps=200, batch=4, patch=256, lr=0.03,
             device="cpu", w_ac=2.0, ac_lag=120, w_height=1.0, w_hcorr=1.0, w_slope=0.5, w_spec=0.02, vgg=None,
             rng_seed=7, log_every=0, flow_params=None):
    """The code (1, D) after `steps` of Adam on the code alone.  `rgb` (H, W, 3) uint8 is the texture's photo,
    `height` (H, W) float in [0, 1] its height stretched as in training (`maps.exemplar_height`), or None to fit
    colour only.  Losses and weights are those of train_universal.py.  The same arguments give the same code:
    `rng_seed` seeds the crops and, through torch's own generator, the random directions of the losses."""
    torch.manual_seed(rng_seed)
    if height is not None and model.cfg.out_ch < 4:
        raise ValueError("this model has no height channel")
    model = model.to(device).eval().requires_grad_(False)
    vgg = vgg or VGGSlicedLoss().to(device)
    ex = torch.from_numpy(np.array(rgb, np.uint8)).permute(2, 0, 1).float() / 255.0
    if height is not None:
        h = torch.as_tensor(np.asarray(height, np.float32))
        if h.shape != ex.shape[1:]:
            raise ValueError(f"height {tuple(h.shape)} and photo {tuple(ex.shape[1:])} differ in size")
        ex = torch.cat([ex, h[None]])
    code = code0.detach().to(device).reshape(1, -1).clone().requires_grad_(True)
    opt = torch.optim.Adam([code], lr=lr)
    r = random.Random(rng_seed)
    n_out = patch - ALIGN
    H, W = ex.shape[1:]
    for step in range(1, steps + 1):
        z, c, st = _noise_batch(model, seed, batch, patch, r, device, lattice_params, flow_params)
        gen = model(z, code.repeat(batch, 1), stages=st)[..., c:c + patch, c:c + patch]   # not expand: MPS's linear fails on it
        oy, ox = r.randrange(ALIGN), r.randrange(ALIGN)
        gen = gen[..., oy:oy + n_out, ox:ox + n_out]
        ref = torch.stack([ex[:, y:y + n_out, x:x + n_out] for y, x in
                           ((r.randrange(H - n_out + 1), r.randrange(W - n_out + 1)) for _ in range(batch))]).to(device)
        g3, r3 = gen[:, :3], ref[:, :3]
        fg, fr = vgg.feats(g3), vgg.feats(r3)
        loss = (vgg.sw(fg, fr) + color_stats_loss(g3, r3) + w_spec * spectrum_loss(g3, r3)
                + 0.3 * patchiness_loss(g3, r3) + w_ac * autocorr_loss(g3, r3, ac_lag))
        if height is not None:
            gh, rh = gen[:, 3:4].expand(-1, 3, -1, -1), ref[:, 3:4].expand(-1, 3, -1, -1)
            fgh, frh = vgg.feats(gh), vgg.feats(rh)
            l_h = vgg.sw(fgh, frh) + vgg.sw(vgg.joint(fg, fgh), vgg.joint(fr, frh))
            l_h = l_h + (gh.mean((2, 3)) - rh.mean((2, 3))).abs().mean() + (gh.std((2, 3)) - rh.std((2, 3))).abs().mean()
            loss = (loss + w_height * l_h + w_ac * autocorr_loss(gh, rh, ac_lag)
                    + w_hcorr * color_height_loss(gen[:, :4], ref[:, :4])
                    + w_slope * slope_loss(gh[:, :1], rh[:, :1]) + w_spec * spectrum_loss(gh, rh))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log_every and step % log_every == 0:
            print(f"  fit step {step}/{steps}  loss {loss.item():.4f}", flush=True)
    return code.detach()
