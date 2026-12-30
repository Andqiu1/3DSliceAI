"""Sliced Wasserstein texture loss on multi-scale patches.

Generated and exemplar images are compared as *distributions of patches*: every
k x k patch across all channels (so stacked diffuse + displacement stay aligned)
at several image-pyramid levels.  1-D projections are sorted and matched, which
is the sliced Wasserstein distance.  No paired data and no pretrained network.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _patches(x, k, max_patches):
    p = F.unfold(x, k)                              # (N, C*k*k, L)
    p = p.permute(0, 2, 1).reshape(-1, p.shape[1])  # (N*L, D)
    if p.shape[0] > max_patches:
        p = p[torch.randperm(p.shape[0], device=p.device)[:max_patches]]
    return p


def sliced_wasserstein(a, b, n_proj):
    """a, b: (M, D) point sets of equal size."""
    d = a.shape[1]
    proj = torch.randn(d, n_proj, device=a.device)
    proj = proj / proj.norm(dim=0, keepdim=True)
    pa = (a @ proj).sort(dim=0).values
    pb = (b @ proj).sort(dim=0).values
    return ((pa - pb) ** 2).mean()


@torch.no_grad()
def fit_whiteners(exemplar, levels=4, k=5, eps=1e-3, n=60000):
    """Per-pyramid-level patch whitening fitted on the exemplar (C, H, W).

    Raw patch distances are dominated by colour/low frequencies; whitening makes fine
    detail count.  `eps` (relative to the largest eigenvalue) caps the amplification."""
    out, x = [], exemplar[None].cpu()
    for _ in range(levels):
        p = _patches(x, k, n)
        mu = p.mean(0)
        e, v = torch.linalg.eigh(torch.cov((p - mu).T))
        e = e.clamp(min=0)
        out.append((mu, v @ torch.diag((e + eps * e.max()) ** -0.5) @ v.T))
        x = F.avg_pool2d(x, 2)
    return out


def multiscale_swd(gen, ref, whiteners=None, levels=4, k=5, n_proj=128, max_patches=4096):
    """gen, ref: (N, C, H, W) in [0, 1].  `whiteners` from fit_whiteners (optional)."""
    loss = 0.0
    for lv in range(levels):
        pg = _patches(gen, k, max_patches)
        pr = _patches(ref, k, max_patches)
        if whiteners is not None:
            mu, W = whiteners[lv]
            mu, W = mu.to(pg.device), W.to(pg.device)
            pg, pr = (pg - mu) @ W, (pr - mu) @ W
        m = min(pg.shape[0], pr.shape[0])
        loss = loss + sliced_wasserstein(pg[:m], pr[:m], n_proj)
        if lv + 1 < levels:
            gen, ref = F.avg_pool2d(gen, 2), F.avg_pool2d(ref, 2)
    return loss / levels


class VGGSlicedLoss(nn.Module):
    """Sliced Wasserstein distance between VGG-19 feature distributions (Heitz et al. 2021).

    Features at relu1_1 ... relu5_1 are treated as a set of per-pixel feature vectors for the
    generated image and for the exemplar; each layer is matched by random 1-D projections.
    Needs the pretrained weights (`python scripts/train/fetch_vgg.py`, training only).
    """
    LAYERS = (1, 6, 11, 20, 29)          # relu1_1, relu2_1, relu3_1, relu4_1, relu5_1

    def __init__(self, n_proj=128, max_points=16384):
        super().__init__()
        from torchvision.models import VGG19_Weights, vgg19      # lazy: generating textures does not need it
        feats = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[: self.LAYERS[-1] + 1]
        # Average pooling instead of max pooling (as in Gatys et al.): max-pool aliasing prints a
        # periodic grid at the pooling strides (2, 4, 8 px) into the generated texture.
        for i, m in enumerate(feats):
            if isinstance(m, nn.MaxPool2d):
                feats[i] = nn.AvgPool2d(2, 2)
        self.features = feats.eval()
        for p in self.features.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.n_proj, self.max_points = n_proj, max_points

    def _feats(self, x):
        x = (x - self.mean) / self.std
        out = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.LAYERS:
                out.append(x)
        return out

    def forward(self, gen, ref):
        """gen, ref: (N, 3, H, W) in [0, 1].  Sample i of `gen` is compared only with sample i
        of `ref` (a shared model sees a different texture in each sample)."""
        return self.sw(self._feats(gen), self._feats(ref.detach()))

    def feats(self, x):
        """VGG features of (N, 3, H, W) images, one tensor per matched layer (for `sw` and `joint`)."""
        return self._feats(x)

    @staticmethod
    def joint(*feature_lists):
        """Features of several aligned images (e.g. colour and height, from `feats`) joined per layer along the
        channel axis: a sliced Wasserstein loss on them matches the JOINT distribution, so a texture's bright
        stones must also be its high ones, not just colour and height each looking right on their own."""
        return [torch.cat(fs, dim=1) for fs in zip(*feature_lists)]

    def sw(self, feats_gen, feats_ref):
        """The loss of `forward` on precomputed feature lists (per layer, (N, C, h, w))."""
        total = 0.0
        for fg_all, fr_all in zip(feats_gen, feats_ref):
            fr_all = fr_all.detach()
            for i in range(fg_all.shape[0]):
                fg = fg_all[i].flatten(1).t()
                fr = fr_all[i].flatten(1).t()
                m = min(fg.shape[0], fr.shape[0], self.max_points)
                fg = fg[torch.randperm(fg.shape[0], device=fg.device)[:m]]
                fr = fr[torch.randperm(fr.shape[0], device=fr.device)[:m]]
                scale = fr.pow(2).mean().clamp(min=1e-8)           # equalise the layers
                total = total + sliced_wasserstein(fg, fr, self.n_proj) / scale
        return total / (len(feats_gen) * feats_gen[0].shape[0])


def spectrum_loss(gen, ref, smooth=3, eps=1e-8, peak_weight=4.0):
    """Match the 1D power spectra of luminance along x and along y, gen vs ref (N,3,H,W), sample by sample.

    A network that sees its noise on a lattice can leave energy at exactly the lattice frequency (a faint
    regular weave).  Natural textures have no such spike.  The spectrum is averaged over all rows (resp.
    columns), which makes it far less noisy than a single 2D spectrum while still catching lattice
    energy on both axes and on diagonals (a diagonal weave also has a spike in each marginal).
    Windowed (Hann) so the crop edge adds no spikes of its own.  The loss is the mean absolute log-power
    difference plus `peak_weight` times its largest per-sample bins, so one narrow spike is not averaged away."""
    def logps(x):
        g = _luminance(x)
        g = g - g.mean(dim=(1, 2), keepdim=True)
        h, w = g.shape[-2:]
        px = torch.fft.rfft(g * torch.hann_window(w, device=g.device)[None, None, :], dim=2)
        py = torch.fft.rfft(g * torch.hann_window(h, device=g.device)[None, :, None], dim=1)
        px = (px.real ** 2 + px.imag ** 2).mean(dim=1)            # (N, w//2+1), averaged over rows
        py = (py.real ** 2 + py.imag ** 2).mean(dim=2)            # (N, h//2+1), averaged over columns
        out = []
        for p in (px, py):
            p = F.avg_pool1d(p[:, None], smooth, 1, smooth // 2)[:, 0]
            out.append(torch.log(p + eps)[:, 2:])                 # drop DC / lowest bins (window leakage)
        return out
    loss = 0.0
    for a, b in zip(logps(gen), logps(ref.detach())):
        d = (a - b).abs()
        loss = loss + d.mean() + peak_weight * d.topk(max(1, d.shape[1] // 32), dim=1).values.mean()
    return loss / 2


# (sigma_small, sigma_large, window): Gaussian difference bands at roughly octave steps of structure size
# (about 8-16, 16-32, 32-64 and 64-128 px periods) and the window the local energy is averaged over.
# The 192 and 256 px windows measure variation over larger areas; they need training crops of about 512 px
# (a band is skipped when the image is too small to hold at least 2 x 2 windows).
PATCHY_BANDS = ((1.0, 2.0, 64), (2.0, 4.0, 64), (4.0, 8.0, 96), (8.0, 16.0, 128),
                (2.0, 4.0, 192), (4.0, 8.0, 192), (8.0, 16.0, 256))


def patchiness(x, bands=PATCHY_BANDS):
    """How unevenly structure of each size is spread over an image: (N, n_usable_bands).

    Band-pass the luminance (the difference of two Gaussian blurs, periodic at the edge), take the local energy (squared band signal averaged over a sliding window)
    and return its coefficient of variation over positions.  Real crack patterns are patchy (busy at one
    size here, calm there) and give a high value; a generator that repeats one crack size everywhere
    gives a low one.  The edge, where the periodic blur wraps around, is cropped."""
    g = _luminance(x)[:, None]
    h, w = g.shape[-2:]
    fy = torch.fft.fftfreq(h, device=x.device)[:, None]
    fx = torch.fft.rfftfreq(w, device=x.device)[None, :]
    falloff = -2 * torch.pi ** 2 * (fx ** 2 + fy ** 2)      # a blur of width s multiplies the spectrum by exp(s^2 * this)
    spectrum = torch.fft.rfft2(g)                           # one transform serves every band
    out = []
    for s0, s1, win in bands:
        m = int(3 * s1)                                     # the periodic blur is wrong this close to the edge
        if min(h, w) - 2 * m < win + win // 2:              # fewer than 2 x 2 windows: no statistic
            continue
        band = torch.exp(s0 ** 2 * falloff) - torch.exp(s1 ** 2 * falloff)
        e = (torch.fft.irfft2(spectrum * band, s=(h, w)) ** 2)[..., m:-m, m:-m]
        loc = F.avg_pool2d(e, win, stride=win // 2).flatten(1)
        out.append(loc.std(dim=1) / (loc.mean(dim=1) + 1e-8))
    return torch.stack(out, dim=1) if out else g.new_zeros((g.shape[0], 0))


def patchiness_loss(gen, ref, floor=0.02):
    """Match, per sample and per size band, the unevenness of generated structure to that of the exemplar
    crop it is paired with (log ratio, so a band at 0.05 against 0.4 counts as much as 0.4 against 3).

    Comparing each generated patch with a random exemplar patch rewards the *average* patch, whose
    crack sizes are even everywhere; this term asks for the typical amount of variation instead."""
    pg, pr = patchiness(gen), patchiness(ref.detach())
    if pg.shape[1] == 0:                                    # an image too small for any band has nothing to match
        return gen.new_zeros(())
    return (torch.log(pg + floor) - torch.log(pr + floor)).abs().mean()


BLOTCH_BANDS = ((1.5, 3.0, 16), (3.0, 6.0, 24), (6.0, 12.0, 48))     # (sigma_small, sigma_large, window) px
BLOTCH_Q = (0.9, 0.98)


def blotch_energy(x, bands=BLOTCH_BANDS, qs=BLOTCH_Q):
    """Upper quantiles of local band-pass energy, (N, bands * quantiles): for each band (difference of two Gaussian
    blurs of the colour, periodic at the edge, energy summed over the channels and averaged over a window), the
    0.9 and 0.98 quantiles over windows.  A blotch (a dark mark on rock, a white fleck on marble, a smudge on a
    cobblestone) is a window far busier than the rest, so it raises the upper quantiles."""
    h, w = x.shape[-2:]
    fy = torch.fft.fftfreq(h, device=x.device)[:, None]
    fx = torch.fft.rfftfreq(w, device=x.device)[None, :]
    falloff = -2 * torch.pi ** 2 * (fx ** 2 + fy ** 2)
    spec = torch.fft.rfft2(x[:, :3].float())
    q = torch.tensor(qs, device=x.device)
    out = []
    for s0, s1, win in bands:
        m = int(3 * s1)
        if min(h, w) - 2 * m < 3 * win:
            continue
        band = torch.exp(s0 ** 2 * falloff) - torch.exp(s1 ** 2 * falloff)
        e = (torch.fft.irfft2(spec * band, s=(h, w)) ** 2).sum(1, keepdim=True)[..., m:-m, m:-m]
        loc = F.avg_pool2d(e, win, stride=win // 2).flatten(1)
        out.append(torch.quantile(loc, q, dim=1).T)
    return torch.cat(out, 1) if out else x.new_zeros((x.shape[0], 0))


def blotch_loss(gen, ref, floor=1e-5):
    """Penalize blotches: how far the upper quantiles of the generated crop's local band energy (`blotch_energy`)
    rise above those of the photo crop it is paired with, as a log ratio, one-sided (fewer blotches than the photo
    cost nothing; the other losses keep the texture from going flat)."""
    eg, er = blotch_energy(gen), blotch_energy(ref.detach())
    if eg.shape[1] == 0:
        return gen.new_zeros(())
    return F.relu(torch.log(eg + floor) - torch.log(er + floor)).mean()


def coarse_color_loss(gen, ref, scales=(8, 16, 32), n_proj=32):
    """Sliced Wasserstein distance between the colours of `gen` and `ref` (N,3+,H,W) averaged over k x k px, for each
    k in `scales`, sample by sample.  `color_stats_loss` matches only a crop's mean and covariance, which bricks of
    one mixed colour with speckle inside satisfy as well as bricks of different colours; at the size of a brick the
    colours have to be spread the way the photo's are (blue and brown pavers, not all grey ones)."""
    out = gen.new_zeros(())
    used = 0
    for k in scales:
        if min(gen.shape[-2:]) < 2 * k:
            continue
        g = F.avg_pool2d(gen[:, :3], k).flatten(2)                  # (N, 3, P)
        r = F.avg_pool2d(ref[:, :3].detach(), k).flatten(2)
        d = torch.randn(3, n_proj, device=gen.device, dtype=gen.dtype)
        d = d / d.norm(dim=0, keepdim=True)
        pg = torch.einsum("ncp,cd->ndp", g, d).sort(dim=2)[0]
        pr = torch.einsum("ncp,cd->ndp", r, d).sort(dim=2)[0]
        out = out + (pg - pr).abs().mean()
        used += 1
    return out / max(used, 1)


def color_stats_loss(gen, ref):
    """Match the colour distribution's first two moments, sample by sample: per-channel mean and the 3x3
    channel covariance of (N,3,H,W) images.  Keeps colours right when the texture is chosen by a code
    (and the patch loss with per-texture whitening is not used)."""
    def moments(x):
        f = x.flatten(2)
        m = f.mean(dim=2)
        c = f - m[..., None]
        return m, torch.bmm(c, c.transpose(1, 2)) / f.shape[2]
    mg, cg = moments(gen)
    mr, cr = moments(ref.detach())
    return (mg - mr).abs().mean() + 20.0 * (cg - cr).abs().mean()


def _luminance(x):
    return 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]


def _edge_energy(g):
    """Squared gradient magnitude of a (N,H,W) luminance image after a light binomial blur."""
    k = torch.tensor([1.0, 2.0, 1.0], device=g.device) / 4.0
    b = F.conv2d(g[:, None], (k[:, None] * k[None, :])[None, None], padding=1)[:, 0]
    gx = b[:, 1:-1, 2:] - b[:, 1:-1, :-2]
    gy = b[:, 2:, 1:-1] - b[:, :-2, 1:-1]
    return gx ** 2 + gy ** 2


def axis_autocorr(s, max_lag):
    """Normalised autocorrelation of (N,H,W) signals along x and along y: (N, 2, max_lag) for lags 1..max_lag.

    Linear (zero-padded) correlation, each lag divided by the number of pixel pairs that contribute, so the
    estimate is not biased towards small lags; the mean is removed and lag 0 is 1.  Periodic structure
    (courses of bricks, plank edges, tiles) shows up as peaks at its pitch; the width of the central peak is the
    size of the grain."""
    _, h, w = s.shape
    max_lag = min(max_lag, h - 2, w - 2)
    s = s - s.mean(dim=(1, 2), keepdim=True)
    f = torch.fft.rfft2(s, s=(2 * h, 2 * w))
    ac = torch.fft.irfft2(f.real ** 2 + f.imag ** 2, s=(2 * h, 2 * w))
    lags = torch.arange(max_lag + 1, device=s.device, dtype=s.dtype)
    ax = ac[:, 0, :max_lag + 1] / (h * (w - lags))
    ay = ac[:, :max_lag + 1, 0] / (w * (h - lags))
    v0 = ax[:, :1].clamp(min=1e-10)
    return torch.stack([ax, ay], dim=1)[:, :, 1:] / v0[:, None]


def autocorr_profiles(x, max_lag):
    """(N, 4 * max_lag): autocorrelation along x and y of the luminance and of the edge energy, for (N,3,H,W)
    images.  The edge-energy version shows mortar lines and plank edges even when brick colours vary."""
    g = _luminance(x)
    return torch.cat([axis_autocorr(g, max_lag).flatten(1), axis_autocorr(_edge_energy(g), max_lag).flatten(1)], dim=1)


def autocorr_loss(gen, ref, max_lag=96):
    """Mean absolute difference of the autocorrelation profiles (see `autocorr_profiles`) of generated and
    exemplar images, sample by sample.  Needs images at least ~3 x max_lag wide.

    Neither the VGG feature loss (a bag of local features) nor the patch statistics say how far apart
    things sit, so without this term every texture gets the same structure size."""
    a, b = autocorr_profiles(gen, max_lag), autocorr_profiles(ref.detach(), max_lag)
    return (a - b).abs().mean()


def color_height_corr(x, scales=(1, 4, 16), eps=1e-6):
    """Correlation of each colour channel with height, (N, 3 * len(scales)), for (N, 4, H, W) colour + height
    stacks, at the pixel level and after average pooling by each of `scales` (does the bright stone stand high, at
    the size of a stone, not only pixel by pixel)."""
    out = []
    for s in scales:
        y = F.avg_pool2d(x, s) if s > 1 else x
        f = y.flatten(2)
        f = f - f.mean(dim=2, keepdim=True)
        sd = f.pow(2).mean(dim=2).add(eps).sqrt()
        out.append((f[:, :3] * f[:, 3:4]).mean(dim=2) / (sd[:, :3] * sd[:, 3:4]))
    return torch.cat(out, dim=1)


def color_height_loss(gen, ref, scales=(1, 4, 16)):
    """Match, sample by sample, how colour and height go together (see `color_height_corr`).  Feature losses on
    colour and height, even joint ones, barely see whether the relief is the right way up under the colours:
    flipping the height keeps every edge.  This term pins it: in the exemplar the bricks may be the light, high
    parts and the mortar the dark, low ones, and the generated maps must agree."""
    return (color_height_corr(gen, scales) - color_height_corr(ref.detach(), scales)).abs().mean()


def slope_loss(gen_h, ref_h, scales=(1, 2, 4), floor=1e-4):
    """Log ratio of the mean height slope, generated vs exemplar, per sample, at the pixel level and after average
    pooling by 2 and 4.  The slope is what a normal map shows; a height that is right in its large shapes but too
    smooth in the small ones gives normals that are much too flat.  gen_h, ref_h: (N, 1, H, W)."""
    def slopes(h):
        out = []
        for s in scales:
            y = F.avg_pool2d(h, s) if s > 1 else h
            g = (y[..., :, 1:] - y[..., :, :-1]).abs().mean((1, 2, 3)) + (y[..., 1:, :] - y[..., :-1, :]).abs().mean((1, 2, 3))
            out.append(g * s)
        return torch.stack(out, dim=1)
    return (torch.log(slopes(gen_h) + floor) - torch.log(slopes(ref_h.detach()) + floor)).abs().mean()


def _quantiles(x, n):
    """n evenly spaced quantiles of each row of x (D, P), by linear interpolation of the sorted values."""
    s = x.sort(dim=1)[0]
    P = s.shape[1]
    t = torch.linspace(0, P - 1, n, device=x.device, dtype=x.dtype)
    i0 = t.floor().long().clamp(max=P - 1)
    i1 = (i0 + 1).clamp(max=P - 1)
    w = t - i0.to(t.dtype)
    return s[:, i0] * (1 - w) + s[:, i1] * w


def line_features(x, sizes=(3, 7, 15)):
    """(N, 2 * len(sizes), H, W): how much darker (thin dark lines: cracks, joints, grain) and how much lighter (lumps,
    chips) each pixel is than the mean of the k x k px around it, for each k.  A crack is dark at k = 3 already; a
    blob is dark only at the larger k."""
    L = x[:, :3].mean(1, keepdim=True)
    out = []
    for k in sizes:
        m = F.avg_pool2d(F.pad(L, (k // 2,) * 4, mode="reflect"), k, stride=1)
        out += [F.relu(m - L), F.relu(L - m)]
    return torch.cat(out, 1)


def line_loss(gen, ref, n_proj=24, n_pix=8192):
    """Sliced Wasserstein distance, sample by sample, between the `line_features` of `gen` and `ref` (N, 3+, H, W):
    the photo's cracks and joints have to come out as thin and as dark as they are (not as blobs), and the generated
    texture may not add light lumps the photo lacks."""
    fg, fr = line_features(gen).flatten(2), line_features(ref.detach()).flatten(2)
    N, D, P = fg.shape
    if P > n_pix:
        i = torch.randint(0, P, (n_pix,), device=gen.device)
        fg, fr = fg[:, :, i], fr[:, :, i]
    d = torch.randn(D, n_proj, device=gen.device, dtype=gen.dtype).abs()       # non-negative mixes of the responses
    d = d / d.norm(dim=0, keepdim=True)
    pg = torch.einsum("ndp,dk->nkp", fg, d).sort(dim=2)[0]
    pr = torch.einsum("ndp,dk->nkp", fr, d).sort(dim=2)[0]
    return (pg - pr).abs().mean() / (pr.abs().mean() + 1e-3)


def piece_color_loss(gen, field, target, interior_px=3.0, min_px=40, n_q=16, n_proj=16):
    """Colour piece by piece, for one generated sample: gen (3+, H, W), field (N_PL, H, W) its parametric lattice
    (`noise.param_lattice_field`, stride 1, same window), target = (means {type: (m, 3)}, within) from the photo's own
    pieces (`piece_color_stats`), in the colours the sample was trained against.  Two parts:
    - colour spread inside a piece (mean over pieces of the RGB std, away from the joints) against the photo's:
      mixed or smudged tiles have far more of it than the photo's;
    - the colours of whole pieces, per piece type (light and dark tiles of a chequerboard, tiles and corner
      squares): sliced Wasserstein distance between generated and photo piece means.
    Returns a scalar (zero if the window holds too few whole pieces)."""
    means_t, within_t, typed = target
    rgb = gen[:3].flatten(1)
    inner = (torch.minimum(field[4], field[5]) * 12 >= interior_px).flatten()
    if inner.sum() < min_px:
        return gen.new_zeros(())
    val = field[0].flatten()[inner]
    typ = field[1].flatten()[inner] if typed else torch.zeros_like(val)
    key = torch.round(val * 1e4) * 7 + torch.round(typ * 1e3)
    _, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
    n = cnt.shape[0]
    c = rgb[:, inner]
    s1 = torch.zeros(3, n, device=gen.device, dtype=gen.dtype).index_add_(1, inv, c)
    s2 = torch.zeros(3, n, device=gen.device, dtype=gen.dtype).index_add_(1, inv, c * c)
    k = cnt.to(gen.dtype)
    mean = s1 / k
    var = (s2 / k - mean ** 2).clamp(min=0)
    ok = cnt >= min_px
    if ok.sum() < 2:
        return gen.new_zeros(())
    within = (var[:, ok].sum(0) + 1e-6).sqrt().mean()
    loss = (within - within_t).abs() / (within_t + 0.02)
    ptype = torch.zeros(n, device=gen.device, dtype=gen.dtype).index_add_(0, inv, typ) / k
    d = torch.randn(3, n_proj, device=gen.device, dtype=gen.dtype)
    d = d / d.norm(dim=0, keepdim=True)
    used, sw = 0, gen.new_zeros(())
    for t, mt in means_t.items():
        sel = ok & ((ptype - t).abs() < 0.05)
        if sel.sum() < 2 or mt.shape[0] < 2:
            continue
        qg = _quantiles(d.T @ mean[:, sel], n_q)
        qt = _quantiles(d.T @ mt.T.to(gen), n_q)
        sw = sw + (qg - qt).abs().mean()
        used += 1
    return loss + (sw / used / (within_t + 0.02) if used else 0.0)


def piece_color_stats(rgb, field, interior_px=3.0, min_px=200, typed=False):
    """The photo's own pieces, for `piece_color_loss`: rgb (3, H, W) float in [0, 1], field (N_PL, H, W) its lattice
    placed over it.  Returns ({type: (m, 3) piece means}, mean within-piece RGB std, typed)."""
    inner = (torch.minimum(field[4], field[5]) * 12 >= interior_px).flatten()
    val = field[0].flatten()[inner]
    typ = field[1].flatten()[inner] if typed else torch.zeros_like(val)
    key = torch.round(val * 1e4) * 7 + torch.round(typ * 1e3)
    _, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
    n = cnt.shape[0]
    c = rgb.flatten(1)[:, inner].double()
    k = cnt.double()
    mean = torch.zeros(3, n, dtype=torch.float64).index_add_(1, inv, c) / k
    var = (torch.zeros(3, n, dtype=torch.float64).index_add_(1, inv, c * c) / k - mean ** 2).clamp(min=0)
    ptype = torch.zeros(n, dtype=torch.float64).index_add_(0, inv, typ.double()) / k
    ok = cnt >= min_px
    within = float((var[:, ok].sum(0) + 1e-6).sqrt().mean()) if ok.any() else 0.0
    means = {}
    for t in torch.unique(torch.round(ptype[ok] * 1e3) / 1e3).tolist():
        sel = ok & ((ptype - t).abs() < 0.05)
        means[float(t)] = mean[:, sel].T.float()
    return means, within, typed


PROFILE_BINS = 8        # px from a joint: 0-1, 1-2, ... 7-8
LUMP_Q = (0.5, 0.75, 0.9, 0.97)


def _grad_mag(L):
    """|dL/dx| + |dL/dy| (H, W), forward differences, the last row and column repeated."""
    gx = F.pad((L[:, 1:] - L[:, :-1]).abs()[None], (0, 1, 0, 0), mode="replicate")[0]
    gy = F.pad((L[1:, :] - L[:-1, :]).abs()[None, None], (0, 0, 0, 1), mode="replicate")[0, 0]
    return gx + gy


def _lump_maps(L):
    """(H, W) maps whose upper quantiles inside a piece rise with lumps: the gradient of the luminance averaged over
    4 x 4 px, and how much lighter and darker each px is than the 15 x 15 px around it."""
    Lp = L[None, None]
    s4 = F.avg_pool2d(F.pad(Lp, (2, 1, 2, 1), mode="reflect"), 4, stride=1)[0, 0]
    m15 = F.avg_pool2d(F.pad(Lp, (7,) * 4, mode="reflect"), 15, stride=1)[0, 0]
    return [_grad_mag(s4), F.relu(L - m15), F.relu(m15 - L)]


def piece_shape_stats(rgb, field, interior_px=4.0, max_pix=400000, min_step=0.02):
    """How the joints and the insides of pieces look, from (3, H, W) colour and its lattice (N_PL, H, W):
    (profile (B,): mean luminance at 0-1, 1-2, ... px from a joint minus the mean inside pieces, or None where the
    photo shows no clear step at its joints (the lattice only roughly on them); gprofile (B,): mean gradient there (a
    sharp joint has a spike at its edge, a blurred one a low ramp); lumps (3 Q,): quantiles inside pieces, from
    `interior_px` px of a joint, of the `_lump_maps`)."""
    L = rgb[:3].mean(0)
    d = torch.minimum(field[4], field[5]) * 12
    g = _grad_mag(L)
    inner = d >= interior_px
    if inner.sum() < 50:
        return None
    base = L[inner].mean()
    prof, gprof = [], []
    for b in range(PROFILE_BINS):
        m = (d >= b) & (d < b + 1)
        if m.sum() < 20:
            return None
        prof.append(L[m].mean() - base)
        gprof.append(g[m].mean())
    sel = torch.nonzero(inner.flatten()).flatten()
    if sel.numel() > max_pix:
        sel = sel[torch.randint(0, sel.numel(), (max_pix,), device=sel.device)]
    qs = torch.tensor(LUMP_Q, device=L.device, dtype=torch.float32)
    q = torch.cat([torch.quantile(mp.flatten()[sel].float(), qs) for mp in _lump_maps(L)]).to(L.dtype)
    prof, gprof = torch.stack(prof), torch.stack(gprof)
    return (prof, gprof) if (prof[0] - prof[-1]).abs() >= min_step else (None, None), q


def piece_shape_loss(gen, field, target):
    """Joints as sharp and as dark (or light) as the photo's, and the insides of pieces as smooth (no lumps): L1
    between `piece_shape_stats` of the generated sample and of the photo (target, already in the sample's colours),
    each part over its own scale.  Zero if the window has too few joints or insides."""
    st = piece_shape_stats(gen, field, min_step=0.0)
    if st is None or target is None:
        return gen.new_zeros(())
    (p, gp), q = st
    (pt, gpt), qt = target
    loss = (q - qt.to(gen)).abs().mean() / (qt.mean().to(gen) + 0.005)
    if pt is not None:
        pt, gpt = pt.to(gen), gpt.to(gen)
        loss = loss + (p - pt).abs().mean() / (pt.abs().mean() + 0.01) + (gp - gpt).abs().mean() / (gpt.mean() + 0.005)
    return loss
