"""Per-texture shape inputs for irregular textures: directional noise, smooth lines and contour bands.

Repeating textures get their layout from the parametric lattice (`noise.param_lattice_field`).  Irregular ones
(sand ripples, wood grain, cracks, carved layers) had only noise that is the same in every direction, and the
network drew rounded blobs.  This module hands it three things, set per texture by

    flow params = (theta, r, lines, bands, scale[, fine]); fine (default 1) scales the per-stage white noise
    (region.stage_inputs): 0 switches it off for a smooth, polished texture
    theta   main direction of the texture, radians in [0, pi), in pixel coordinates (x right, y down)
    r       stretch along theta (1 = no direction; the noise cells get sqrt(r) longer along theta and
            sqrt(r) shorter across, keeping their area)
    lines   1: add thin smooth lines (where a smooth noise crosses zero; cracks, veins); 0: those channels are 0
    bands   1: add contour bands (sine and cosine of a smooth noise; nested layers, growth rings); 0: zeros
    scale   size of the line and band fields relative to the photo (training rescales the photo)

Exactness: every field is value noise on a sheared and stretched lattice whose coordinates are integer linear
maps of the absolute pixel position, u = (a X + b Y) / (K f) with integer a, b, K, f.  Cell indices come from
int64 floor division and the fraction inside a cell from the exact integer remainder, so any window is the crop
of any larger window and the result does not depend on the distance from the origin.  With r = 1 and theta = 0
the matrix is the identity and the field equals the ordinary coarse noise of `noise.build_input` exactly.
"""
import math

import numpy as np
import torch

from .noise import _CX, _GOLDEN, _SQRT3, _U, _mix

FLOW_K = 64                     # numerator scale of the integer direction matrix (direction steps of ~1/64 rad)
FLOW_LEVEL = 1500               # noise levels of the line and band fields
LINE_PX = (28, 84)              # cell sizes (px, before stretching) of the two line fields
BAND_PX = 160                   # cell size of the band field
BAND_FREQ = 1.25                # contour bands per unit of the band field's standard deviation
N_FLOW = 2 * len(LINE_PX) + 2   # per line field: signed distance, thin line; band field: sine, cosine
NO_FLOW = (0.0, 1.0, 0, 0, 1.0)
R_MAX = 6.0


def flow_matrix(theta, r):
    """Integer rows ((a, b), (c, d)) for the lattice coordinates u = (a X + b Y) / (K f), v = (c X + d Y) / (K f):
    u runs along theta with cells sqrt(r) times longer, v across with cells sqrt(r) times shorter."""
    s = math.sqrt(max(float(r), 1.0))
    ct, st = math.cos(theta), math.sin(theta)
    return ((int(round(FLOW_K * ct / s)), int(round(FLOW_K * st / s))),
            (int(round(-FLOW_K * st * s)), int(round(FLOW_K * ct * s))))


def _corner_hash(base, cx, cy, channels):
    """noise.noise_field's value of lattice cell (cx, cy), for arrays of cells: (channels, *cx.shape) float32."""
    with np.errstate(over="ignore"):
        hx = _mix(base ^ _mix(cx.astype(_U) * _GOLDEN + _CX))
        hy = _mix(base + _mix(cy.astype(_U) * _GOLDEN + _U(0xA0761D6478BD642F)))
        cell = _mix(hy ^ (hx * _CX))
        ch = (np.arange(channels, dtype=np.int64) + 1).astype(_U).reshape((-1,) + (1,) * cell.ndim)
        hc = _mix(cell[None] + ch * _GOLDEN)
    u = (hc >> _U(40)).astype(np.int64).astype(np.float32) / np.float32(1 << 24)
    return (u * np.float32(2.0) - np.float32(1.0)) * _SQRT3


def _base(seed, level):
    with np.errstate(over="ignore"):
        return _mix(_U(int(seed) & 0xFFFFFFFFFFFFFFFF) + _GOLDEN * _U(int(level) + 1))


def smooth_field(seed, level, X, Y, f, M, channels):
    """Unit-variance value noise (channels, len(Y), len(X)) at integer positions X (columns) and Y (rows), on the
    lattice of `flow_matrix` M with cells f position units wide (smoothstep-weighted bilinear, as `build_input`)."""
    (a, b), (c, d) = M
    D = FLOW_K * int(f)
    X = np.asarray(X, np.int64)[None, :]; Y = np.asarray(Y, np.int64)[:, None]
    un, vn = a * X + b * Y, c * X + d * Y
    cu = np.floor_divide(un, D); cv = np.floor_divide(vn, D)
    tu = (un - cu * D).astype(np.float64) / D; tv = (vn - cv * D).astype(np.float64) / D
    su = torch.from_numpy((tu * tu * (3 - 2 * tu)).astype(np.float32))
    sv = torch.from_numpy((tv * tv * (3 - 2 * tv)).astype(np.float32))
    base = _base(seed, level)
    h = lambda i, j: torch.from_numpy(_corner_hash(base, cu + i, cv + j, channels))
    top = (1 - su) * h(0, 0) + su * h(1, 0)
    bot = (1 - su) * h(0, 1) + su * h(1, 1)
    v = (1 - sv) * top + sv * bot
    return v / torch.sqrt(((1 - su) ** 2 + su ** 2) * ((1 - sv) ** 2 + sv ** 2))


def coarse_levels(seed, coarse, x0, y0, w, h, theta, r):
    """The coarse noise levels of `build_input` for stage-0 cells [x0, x0+w) x [y0, y0+h), stretched along theta.
    Level lv keeps its noise level number and cell width, so theta = 0, r = 1 reproduces `build_input` exactly."""
    M = flow_matrix(theta, r)
    X = np.arange(x0, x0 + w, dtype=np.int64); Y = np.arange(y0, y0 + h, dtype=np.int64)
    return [smooth_field(seed, lv, X, Y, f, M, ch) for lv, (f, ch) in enumerate(coarse, start=1)]


def flow_field(seed, x0, y0, w, h, params, step=4):
    """The N_FLOW line and band channels for the cells [x0, x0+w) x [y0, y0+h) of a stage whose cells are `step`
    px wide (4, 2, 1), sampled at each cell's corner pixel: (N_FLOW, h, w) float32."""
    theta, r, lines, bands, scale = params[:5]
    out = torch.zeros(N_FLOW, h, w)
    if not (lines or bands):
        return out
    M = flow_matrix(theta, r)
    X = np.arange(x0 - 1, x0 + w + 1, dtype=np.int64) * step         # one extra cell each side for the gradient
    Y = np.arange(y0 - 1, y0 + h + 1, dtype=np.int64) * step
    if lines:
        for k, px in enumerate(LINE_PX):
            n = smooth_field(seed, FLOW_LEVEL + k, X, Y, max(4, int(round(px * scale))), M, 1)[0]
            gx = (n[1:-1, 2:] - n[1:-1, :-2]) / (2 * step); gy = (n[2:, 1:-1] - n[:-2, 1:-1]) / (2 * step)
            dist = n[1:-1, 1:-1] / torch.sqrt(gx * gx + gy * gy).clamp(min=1e-3)      # px to the zero line
            out[2 * k] = torch.tanh(dist / 6.0)
            out[2 * k + 1] = torch.exp(-(dist / max(1.0, 0.6 * step)) ** 2)
    if bands:
        m = smooth_field(seed, FLOW_LEVEL + 10, X[1:-1], Y[1:-1], max(8, int(round(BAND_PX * scale))), M, 1)[0]
        ph = m * float(2 * np.pi * BAND_FREQ)
        out[-2], out[-1] = torch.sin(ph), torch.cos(ph)
    return out


def transform_flow(params, k=0, flip=False, scale=1.0):
    """Flow params of the same texture after `torch.rot90(x, k, (H, W))`, then a left-right flip, then resizing by
    `scale` (as train_universal.Aug and crop_scaled do)."""
    theta, r, lines, bands, s = params[:5]
    if r > 1:
        theta = (theta - k * math.pi / 2) % math.pi
        if flip:
            theta = (math.pi - theta) % math.pi
    return (theta, r, lines, bands, s * scale, *params[5:])


def measure_flow(img, radius=96, level=0.5):
    """(theta, r) of an image (H, W[, C], values in [0, 1]) from the ellipse of its autocorrelation: the region
    around zero lag where the luminance autocorrelation is above `level`, its second moments weighted by how far
    above.  theta is the long axis (radians in [0, pi)), r the ratio of the long to the short axis
    (so the noise cells get the photo's aspect), clipped to [1, R_MAX]; r < 1.3 counts as no direction."""
    x = np.asarray(img, np.float64)
    if x.ndim == 3:
        x = x.mean(-1)
    x = x - x.mean()
    fx = np.fft.rfft2(x)
    ac = np.fft.irfft2(np.abs(fx) ** 2, s=x.shape)
    ac = np.fft.fftshift(ac / ac[0, 0])
    cy, cx = x.shape[0] // 2, x.shape[1] // 2
    ac = ac[cy - radius:cy + radius + 1, cx - radius:cx + radius + 1]
    above = ac > level
    reach = np.zeros_like(above); reach[radius, radius] = True
    while True:                                                         # the connected region around zero lag
        grown = reach.copy()
        grown[1:] |= reach[:-1]; grown[:-1] |= reach[1:]; grown[:, 1:] |= reach[:, :-1]; grown[:, :-1] |= reach[:, 1:]
        grown &= above
        if (grown == reach).all():
            break
        reach = grown
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    wgt = np.where(reach, ac - level, 0.0)
    if wgt.sum() <= 0:
        return 0.0, 1.0
    cov = np.array([[(wgt * xx * xx).sum(), (wgt * xx * yy).sum()], [(wgt * xx * yy).sum(), (wgt * yy * yy).sum()]]) / wgt.sum()
    lam, vec = np.linalg.eigh(cov)
    r = float(np.sqrt(lam[1] / max(lam[0], 1e-6)))
    if r < 1.3:
        return 0.0, 1.0
    theta = float(math.atan2(vec[1, 1], vec[0, 1]) % math.pi)
    return theta, min(r, R_MAX)


def flow_params_for(model, stored, name, img=None):
    """Flow params to render texture `name` with `model`: None for a model without flow inputs, else the params
    stored in its checkpoint (`stored`, from model.pt's "flow_params"), else measured from `img` (H, W, 3 in
    [0, 1]) with lines and bands off.  A model without flow inputs gets the stored params only when they carry a
    fine-noise gain (the 6th element, see `--no-fine`), else None."""
    if not (model.cfg.flow or model.cfg.flow_dir):
        return tuple(stored[name]) if stored and name in stored and len(stored[name]) > 5 else None
    if stored and name in stored:
        return tuple(stored[name])
    th, r = measure_flow(img) if (img is not None and model.cfg.flow_dir) else (0.0, 1.0)
    return (th, r, 0, 0, 1.0)
