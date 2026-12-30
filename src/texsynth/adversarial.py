"""A detector loss: patch discriminators trained alongside the generator.

`scripts/measure/realism_check.py` showed that a small CNN trained from scratch tells generated crops from photo crops
far more reliably than the VGG statistics can measure (the VGG score halved while detectability stayed put).
Here the same kind of network becomes a training signal: it learns to tell photo crops from generated ones, and
the generator is pushed to be told apart less often.  One network per scale (full, 1/2 and 1/4 size), each
fully convolutional with a ~60 px view, giving a map of real/fake scores, so it judges local shapes (cracks,
strands, ripples) rather than a whole image.  It also sees the texture code (a projection term), so it judges
"is this a good crop of this texture", not "is this a crop of any texture".  Training uses the logistic loss
with an R1 gradient penalty on the photo crops, which keeps the discriminator smooth and training stable.
Only the training changes: the generator itself and its guarantees are untouched.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchDisc(nn.Module):
    def __init__(self, in_ch=4, embed_dim=64, ch=(32, 64, 128, 128)):
        super().__init__()
        chs = (in_ch,) + tuple(ch)
        self.convs = nn.ModuleList(nn.Conv2d(a, b, 3, stride=1 if i == 0 else 2, padding=1)
                                   for i, (a, b) in enumerate(zip(chs, chs[1:])))
        self.head = nn.Conv2d(chs[-1], 1, 1)
        self.proj = nn.Linear(embed_dim, chs[-1])

    def forward(self, x, code):
        x = x * 2 - 1
        for c in self.convs:
            x = F.leaky_relu(c(x), 0.2)
        return self.head(x) + (x * self.proj(code)[:, :, None, None]).sum(1, keepdim=True) / x.shape[1] ** 0.5


class MultiScaleDisc(nn.Module):
    def __init__(self, in_ch=4, embed_dim=64, scales=(1, 2, 4)):
        super().__init__()
        self.scales = tuple(scales)
        self.nets = nn.ModuleList(PatchDisc(in_ch, embed_dim) for _ in self.scales)

    def forward(self, x, code):
        """List of score maps, one per scale."""
        return [net(x if s == 1 else F.avg_pool2d(x, s), code) for s, net in zip(self.scales, self.nets)]


def d_loss(disc, real, fake, code, r1=0.0):
    """Discriminator loss on photo crops `real` and generated crops `fake` (detached here), with the R1 penalty
    r1 / 2 * |d score / d real|^2 when r1 > 0.  Also returns the accuracy (share of crops told apart) per scale."""
    code = code.detach()
    real = real.detach().requires_grad_(r1 > 0)
    sr, sf = disc(real, code), disc(fake.detach(), code)
    loss = sum(F.softplus(-a).mean() + F.softplus(b).mean() for a, b in zip(sr, sf)) / len(sr)
    if r1 > 0:
        g, = torch.autograd.grad(sum(a.mean((1, 2, 3)).sum() for a in sr), real, create_graph=True)   # per-crop score
        loss = loss + r1 / 2 * g.pow(2).sum((1, 2, 3)).mean()
    acc = [0.5 * ((a.mean((1, 2, 3)) > 0).float().mean() + (b.mean((1, 2, 3)) < 0).float().mean()).item() for a, b in zip(sr, sf)]
    return loss, acc


def g_loss(disc, fake, code):
    """Generator loss: the non-saturating logistic loss, averaged over scales.  The discriminator's weights get
    gradients here too: call it with the discriminator's parameters frozen or zero their gradients after."""
    return sum(F.softplus(-s).mean() for s in disc(fake, code.detach())) / len(disc.scales)
