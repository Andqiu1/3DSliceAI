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
    Needs the pretrained weights (`python scripts/fetch_vgg.py`, training only).
    """
    LAYERS = (1, 6, 11, 20, 29)          # relu1_1, relu2_1, relu3_1, relu4_1, relu5_1

    def __init__(self, n_proj=128, max_points=16384):
        super().__init__()
        from torchvision.models import VGG19_Weights, vgg19      # lazy: only training needs it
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
        total = 0.0
        for fg_all, fr_all in zip(self._feats(gen), self._feats(ref.detach())):
            for i in range(fg_all.shape[0]):
                fg = fg_all[i].flatten(1).t()
                fr = fr_all[i].flatten(1).t()
                m = min(fg.shape[0], fr.shape[0], self.max_points)
                fg = fg[torch.randperm(fg.shape[0], device=fg.device)[:m]]
                fr = fr[torch.randperm(fr.shape[0], device=fr.device)[:m]]
                scale = fr.pow(2).mean().clamp(min=1e-8)           # equalise the layers
                total = total + sliced_wasserstein(fg, fr, self.n_proj) / scale
        return total / (len(self.LAYERS) * gen.shape[0])


def spectrum_loss(gen, ref, smooth=3, eps=1e-8, peak_weight=4.0):
    """Match the 1D power spectra of luminance along x and along y, gen vs ref (N,3,H,W), sample by sample.

    A network that sees its noise on a lattice can leave energy at exactly the lattice frequency (a faint
    regular weave).  Natural textures have no such spike.  The spectrum is averaged over all rows (resp.
    columns), which makes it far less noisy than a single 2D spectrum while still catching lattice
    energy on both axes and on diagonals (a diagonal weave also has a spike in each marginal).
    Windowed (Hann) so the crop edge adds no spikes of its own.  The loss is the mean absolute log-power
    difference plus `peak_weight` times its largest per-sample bins, so one narrow spike is not averaged away."""
    def logps(x):
        g = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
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


def _gauss_blur(x, sigma):
    """Gaussian blur of (N,1,H,W) by multiplying the spectrum (periodic boundary; the caller crops the edge)."""
    h, w = x.shape[-2:]
    fy = torch.fft.fftfreq(h, device=x.device)[:, None]
    fx = torch.fft.rfftfreq(w, device=x.device)[None, :]
    k = torch.exp(-2 * (torch.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))
    return torch.fft.irfft2(torch.fft.rfft2(x) * k, s=(h, w))


def patchiness(x, bands=PATCHY_BANDS):
    """How unevenly structure of each size is spread over an image: (N, n_usable_bands).

    Band-pass the luminance, take the local energy (squared band signal averaged over a sliding window)
    and return its coefficient of variation over positions.  Real crack patterns are patchy (busy at one
    size here, calm there) and give a high value; a generator that repeats one crack size everywhere
    gives a low one.  The edge, where the periodic blur wraps around, is cropped."""
    g = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None]
    out = []
    for s0, s1, win in bands:
        b = _gauss_blur(g, s0) - _gauss_blur(g, s1)
        m = int(3 * s1)                                     # the periodic blur is wrong this close to the edge
        e = (b ** 2)[..., m:-m, m:-m]
        if min(e.shape[-2:]) < win + win // 2:              # fewer than 2 x 2 windows: no statistic
            continue
        loc = F.avg_pool2d(e, win, stride=win // 2).flatten(1)
        out.append(loc.std(dim=1) / (loc.mean(dim=1) + 1e-8))
    return torch.stack(out, dim=1)


def patchiness_loss(gen, ref, floor=0.02):
    """Match, per sample and per size band, the unevenness of generated structure to that of the exemplar
    crop it is paired with (log ratio, so a band at 0.05 against 0.4 counts as much as 0.4 against 3).

    Comparing each generated patch with a random exemplar patch rewards the *average* patch, whose
    crack sizes are even everywhere; this term asks for the typical amount of variation instead."""
    pg, pr = patchiness(gen), patchiness(ref.detach())
    return (torch.log(pg + floor) - torch.log(pr + floor)).abs().mean()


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
    n, h, w = s.shape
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
