"""The detector loss: score maps per scale, a finite R1 penalty, and the generator loss leaving the detector alone."""
import torch

from texsynth.adversarial import MultiScaleDisc, d_loss, g_loss


def test_detector_losses():
    torch.manual_seed(0)
    d = MultiScaleDisc(in_ch=4, embed_dim=8)
    real, fake, code = torch.rand(3, 4, 64, 64), torch.rand(3, 4, 64, 64, requires_grad=True), torch.randn(3, 8)
    maps = d(real, code)
    assert [m.shape[-1] for m in maps] == [8, 4, 2]
    l0, acc = d_loss(d, real, fake, code)
    l1, _ = d_loss(d, real, fake, code, r1=10.0)
    assert torch.isfinite(l1) and l1 > l0 and len(acc) == 3
    d.requires_grad_(False)
    g_loss(d, fake, code).backward()
    d.requires_grad_(True)
    assert fake.grad is not None and fake.grad.abs().sum() > 0
    assert all(p.grad is None for p in d.parameters())
