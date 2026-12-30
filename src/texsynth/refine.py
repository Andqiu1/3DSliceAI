"""A clean-up network on top of the exemplar patches (texsynth.patches): the patch method lays real pieces of the
photo on a hashed grid; this network removes what gives it away (cross-faded ghosts, two bricks showing through
each other, soft seams between cells), trained so its output cannot be told from the photo.

The network is a stack of unpadded ("valid") convolutions on the patch method's colour and height, with a
residual output that starts at zero (it starts as the patch method itself). It has no normalization, pooling or
stride, so each output pixel depends only on the input within `HALO` px: a region is made by computing the patch
method over the region plus the halo and running the network, and regions made independently agree at their edges
at any distance, as the patch method's own do.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .patches import (HEIGHT_BLEND, WARP, _line_free, cell_size, flatten_height, joints_for, layout_for, patch_region,
                      second_vector, symmetries_for)

DILATIONS = (1, 1, 2, 4, 8, 16, 8, 4, 2, 1, 1)
HALO = sum(DILATIONS)                    # 3 x 3 convolutions: each removes its dilation from every side


class Refiner(nn.Module):
    def __init__(self, ch=4, width=96, dilations=DILATIONS, extra=1):
        super().__init__()
        self.ch, self.extra, self.dilations = ch, extra, tuple(dilations)
        chs = (ch + extra,) + (width,) * (len(dilations) - 1)
        self.convs = nn.ModuleList(nn.Conv2d(a, width, 3, dilation=d) for a, d in zip(chs, dilations[:-1]))
        self.out = nn.Conv2d(width, ch, 3, dilation=dilations[-1])
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    @property
    def halo(self):
        return sum(self.dilations)

    def forward(self, x):
        """x (N, ch + extra, H, W) in [0, 1]: colour and height, then the seam map -> (N, ch, H - 2 halo, W - 2 halo)
        colour and height in [0, 1]."""
        x = x[:, :self.ch + self.extra]
        h = x * 2 - 1
        for c in self.convs:
            h = F.leaky_relu(c(h), 0.2)
        k = self.halo
        return (x[:, :self.ch, k:-k, k:-k] + self.out(h)).clamp(0, 1)


class Selector(nn.Module):
    """The clean-up network given the copies themselves instead of their blend: where cells cross-fade it can choose
    one copy per pixel (cut at a joint, say) rather than un-blend them.  Input (`patch_input(parts=True)`): blend,
    seam map, the four copies and their weights.  Output: the copies mixed by softmax(log weight + learned logit),
    plus a learned residual; both start at zero, so it starts as the patch method's own blend."""
    parts = True

    def __init__(self, ch=4, width=96, dilations=DILATIONS):
        super().__init__()
        self.ch, self.dilations = ch, tuple(dilations)
        chs = (ch + 1 + 5 * ch,) + (width,) * (len(dilations) - 1)
        self.convs = nn.ModuleList(nn.Conv2d(a, width, 3, dilation=d) for a, d in zip(chs, dilations[:-1]))
        self.out = nn.Conv2d(width, 4 + ch, 3, dilation=dilations[-1])
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    @property
    def halo(self):
        return sum(self.dilations)

    def forward(self, x, with_select=False):
        """x (N, 25, H, W) -> (N, ch, H - 2 halo, W - 2 halo) in [0, 1] (and the choice weights (N, 4, ...))."""
        c = self.ch
        h = x * 2 - 1
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.2)
        y = self.out(h)
        k = self.halo
        xc = x[..., k:-k, k:-k]
        v = xc[:, c + 1:c + 1 + 4 * c].unflatten(1, (4, c))                 # (N, 4, ch, h, w)
        wt = xc[:, c + 1 + 4 * c:c + 5 + 4 * c]                             # (N, 4, h, w)
        a = torch.softmax(torch.log(wt + 1e-6) + y[:, :4], dim=1)
        out = ((a[:, :, None] * v).sum(1) + y[:, 4:]).clamp(0, 1)
        return (out, a) if with_select else out


LINES_SIZE = 0.42      # strip width, as a share of the photo, when only long lines lay it out
LINES_FREE = 0.1       # ... as long as this share of each axis is left free of lines


def _lines_size(lines, shape, size, margin):
    """The widest strip, up to LINES_SIZE of the photo, that still leaves LINES_FREE of each axis with lines free of
    them (strips that hold no line start there, so no line is cut short)."""
    for s_ in range(int(LINES_SIZE * min(shape)) // 16 * 16, size, -16):
        ok = True
        for ls, n in zip(lines, (shape[1], shape[0])):
            if ls:
                _, lens = _line_free(margin + 8, n - s_ - margin - 8, ls, s_, margin)
                ok &= float(lens.sum()) >= LINES_FREE * n
        if ok:
            return s_
    return size


def prepare(rgb, height):
    """Everything the patch method needs for one photo: rgb (H, W, 3) and height (H, W) float in [0, 1] -> dict with
    the flattened exemplar `ex` (H, W, 4) and the patch settings.  As `patches.extend` sets it up but for two things:
    a lattice without joints gets least-cost seams (`quilt`), and long lines alone get wider strips (`_lines_size`)."""
    rgb = np.asarray(rgb, np.float32)
    lat, lines = layout_for(rgb)
    size, margin = cell_size(lat, rgb.shape[:2])
    eh = flatten_height(np.asarray(height, np.float32), size / 4)
    flat = np.stack([flatten_height(rgb[..., c], size / 2) for c in range(3)], axis=2).clip(0.0, 1.0)
    joints = joints_for(rgb, lat, lines, target=size)
    laid = bool(lat or lines[0] or lines[1])
    quilt = bool(lat) and joints is None        # long lines alone (a seam, a crack, a painted line: the special
    # photos) keep their cross-faded strips, which keep each line whole; seams would cut them
    second = second_vector(rgb, lat[0]) if quilt and len(lat) == 1 else None
    if not lat and (lines[0] or lines[1]):      # wide strips: a long feature (a tyre track, a barrel's hoop) is whole
        size = _lines_size(lines, rgb.shape[:2], size, margin)      # only inside one
    return dict(ex=np.concatenate([flat, eh[..., None]], axis=2).astype(np.float32), lattice=lat, lines=lines,
                size=size, margin=margin, turns=symmetries_for(rgb, eh, lat, lines),
                warp=0.0 if laid else WARP * margin, joints=joints,
                quilt=quilt,      # no joints to cut on: copies meet on min-cost seams
                quilt_lattice=None if second is None else (tuple(lat[0]), second))


def patch_input(prep, seed, x0, y0, w, h, parts=False):
    """(h, w, 5) float32: the patch method's colour and height over the region, with the settings of `prepare`, and
    its seam map (`patch_region(seam=True)`, times 4/3: 1 where four cells cross-fade evenly).  With `parts`,
    (h, w, 25): then the four copies' colour and height (16) and their weights in the blend (4)."""
    lat = prep["lattice"]
    r = patch_region(prep["ex"], seed, x0, y0, w, h, lattice=lat, size=prep["size"], margin=prep["margin"],
                     preserve=0.0 if lat else 1.0, height_blend=0.0 if lat else HEIGHT_BLEND,
                     lines=prep["lines"], seam=True, parts=parts, turns=prep.get("turns", ((0, 0, 0),)),
                     warp=prep.get("warp", 0.0), joints=prep.get("joints"), quilt=prep.get("quilt", False) and not parts,
                     quilt_lattice=prep.get("quilt_lattice"))
    out = [r[0], (r[1] * (4.0 / 3.0))[..., None]]
    if parts:
        out += [r[2].transpose(1, 2, 0, 3).reshape(h, w, -1), r[3].transpose(1, 2, 0)]
    return np.concatenate(out, axis=2)


@torch.no_grad()
def refine_region(model, prep, seed, x0, y0, w, h, device="cpu"):
    """(h, w, 4) float32 colour and height of the region [x0, x0 + w) x [y0, y0 + h): the patch method over the
    region plus the halo, cleaned up by `model` (None gives the patch method alone). Where the copies meet on
    min-cost seams (`prep["quilt"]`) each pixel already comes from one copy, so the model is not used."""
    if model is None or prep.get("quilt"):
        return patch_input(prep, seed, x0, y0, w, h)[..., :4]
    k = model.halo
    x = patch_input(prep, seed, int(x0) - k, int(y0) - k, w + 2 * k, h + 2 * k, parts=getattr(model, "parts", False))
    t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].to(device)
    return model(t)[0].permute(1, 2, 0).float().cpu().numpy()
