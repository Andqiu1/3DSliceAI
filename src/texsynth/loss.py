"""Sliced Wasserstein texture loss on multi-scale patches.

Generated and exemplar images are compared as *distributions of patches*: every
k x k patch across all channels (so stacked diffuse + displacement stay aligned)
at several image-pyramid levels.  1-D projections are sorted and matched, which
is the sliced Wasserstein distance.  No paired data and no pretrained network.
"""
import torch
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
