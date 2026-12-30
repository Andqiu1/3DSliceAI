"""Per-texture colour correction: one affine map in RGB that gives the generator's output the exemplar's colour
mean and covariance.

The universal model's encoder often gets a texture's colour slightly wrong (an olive cast on a pale pink brick)
while a fitted code shows the generator can make the right colour.  The colour statistics of the exemplar are
known exactly, so they need not be learned: generate one sample region with the texture's code, compute the
linear map that sends its colour distribution to the exemplar's (the closed-form optimal-transport map between
two Gaussians), and apply it to every generated pixel.  The map is pointwise and the same everywhere, so the
seam, determinism and random-access guarantees are unchanged.
"""
import numpy as np
import torch

STATS_ORIGIN = 1 << 20          # where the sample region is generated (any fixed place works)
STATS_SIZE = 512


def _sqrtm(S):
    w, V = np.linalg.eigh(S)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def _isqrtm(S, eps):
    w, V = np.linalg.eigh(S)
    return (V / np.sqrt(np.clip(w, 0, None) + eps)) @ V.T


def match_transform(gen, ex, eps=1e-5, max_gain=1.5):
    """gen, ex: (..., 3) arrays of RGB in [0, 1] (any number of pixels).  Returns (A, b), 3x3 and 3, such that
    A @ x + b has the mean and covariance of `ex` when x has those of `gen`.  Gains along any direction are
    capped at `max_gain` so a nearly flat sample is not blown up."""
    g = np.asarray(gen, np.float64).reshape(-1, 3)
    e = np.asarray(ex, np.float64).reshape(-1, 3)
    mg, me = g.mean(0), e.mean(0)
    Sg = np.cov(g, rowvar=False) + eps * np.eye(3)
    Se = np.cov(e, rowvar=False) + eps * np.eye(3)
    Rg = _sqrtm(Sg); Rgi = _isqrtm(Sg, eps)
    A = Rgi @ _sqrtm(Rg @ Se @ Rg) @ Rgi            # symmetric positive definite, A Sg A = Se
    w, V = np.linalg.eigh((A + A.T) / 2)
    A = (V * np.clip(w, 1.0 / max_gain, max_gain)) @ V.T
    return A, me - A @ mg


def apply_transform(x, A, b):
    """x: (3, H, W) float tensor; returns A x + b clamped to [0, 1]."""
    At = torch.as_tensor(A, dtype=x.dtype, device=x.device)
    bt = torch.as_tensor(b, dtype=x.dtype, device=x.device)
    return (torch.einsum("ij,jhw->ihw", At, x) + bt[:, None, None]).clamp(0, 1)


def color_transform(model, seed, exemplar, code=None, lattice_params=None, device="cpu", flow_params=None):
    """(A, b) for one texture: `exemplar` is (H, W, 3) uint8 or float in [0, 1].  Generates the STATS_SIZE sample
    region at STATS_ORIGIN with the texture's code and lattice, and matches its colours to the exemplar's."""
    from .region import generate_region_float
    ex = np.asarray(exemplar)
    ex = ex.astype(np.float64) / 255.0 if ex.dtype == np.uint8 else ex.astype(np.float64)
    g = generate_region_float(model, seed, STATS_ORIGIN, STATS_ORIGIN, STATS_SIZE, STATS_SIZE, device=device,
                              code=code, lattice_params=lattice_params, flow_params=flow_params)[:3]
    return match_transform(g.permute(1, 2, 0).numpy(), ex[..., :3])
