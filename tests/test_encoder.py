"""Exemplar encoder and the checkpoint that carries it.  A stub stands in for VGG so no download is needed."""
import torch
import torch.nn as nn

from texsynth import checkpoint
from texsynth.encoder import ExemplarEncoder, VGG_CHANNELS
from texsynth.model import GenConfig, Generator
from texsynth.noise import build_input


class StubVGG:
    """Same interface the encoder uses from VGGSlicedLoss: .mean, .to(), ._feats(x) -> 5 feature maps."""
    def __init__(self):
        torch.manual_seed(0)
        self.mean = torch.zeros(1)
        self.convs = [nn.Conv2d(3, c, 3, padding=1) for c in VGG_CHANNELS]

    def to(self, device):
        self.mean = self.mean.to(device)
        return self

    def _feats(self, x):
        return [torch.relu(c(x)) for c in self.convs]


def make_encoder():
    e = ExemplarEncoder(embed_dim=16, hidden=32)
    e._vgg = [StubVGG()]
    return e


def test_encoder_shapes_and_determinism():
    e = make_encoder()
    img = torch.rand(3, 100, 120)
    a, b = e.encode(img, crops=4, size=64), e.encode(img, crops=4, size=64)
    assert a.shape == (16,) and torch.equal(a, b)
    assert e(torch.rand(5, 3, 64, 64)).shape == (5, 16)


def test_different_textures_give_different_codes():
    e = make_encoder()
    flat = torch.full((3, 64, 64), 0.5)
    noisy = torch.rand(3, 64, 64)
    assert (e.encode(flat, crops=2, size=64) - e.encode(noisy, crops=2, size=64)).abs().max() > 1e-4


def test_checkpoint_roundtrip_keeps_generator_and_encoder(tmp_path):
    cfg = GenConfig(n_textures=1, embed_dim=16, widths=(24, 16, 12))
    model = Generator(cfg).eval()
    e = make_encoder()
    img = torch.rand(3, 64, 64)
    code = e.encode(img, crops=2, size=64)
    checkpoint.save(tmp_path / "m.pt", model, ["_none"], 5, {"tex": code}, e)
    m2, codes, seed = checkpoint.load(tmp_path / "m.pt")
    assert list(codes) == ["tex"] and torch.equal(codes["tex"], code) and seed == 5
    e2 = checkpoint.load_encoder(tmp_path / "m.pt")
    e2._vgg = [StubVGG()]
    assert torch.allclose(e2.encode(img, crops=2, size=64), code, atol=1e-6)
    z = build_input(cfg.noise_ch, cfg.coarse, 5, 0, 0, 40, 40)[None]
    assert torch.allclose(model(z, code[None]), m2(z, codes["tex"][None]), atol=1e-6)


def test_old_checkpoints_have_no_encoder(tmp_path):
    model = Generator(GenConfig(n_textures=2))
    checkpoint.save(tmp_path / "old.pt", model, ["a", "b"], 1)
    assert checkpoint.load_encoder(tmp_path / "old.pt") is None
    _, codes, _ = checkpoint.load(tmp_path / "old.pt")
    assert set(codes) == {"a", "b"}


def test_color_stats_loss():
    from texsynth.loss import color_stats_loss
    g = torch.Generator().manual_seed(0)
    ref = torch.rand(2, 3, 64, 64, generator=g) * 0.3 + 0.3
    assert color_stats_loss(ref.clone(), ref).item() < 1e-6
    shifted = (ref + 0.1).requires_grad_(True)
    loss = color_stats_loss(shifted, ref)
    assert loss.item() > 0.05
    loss.backward()
    assert shifted.grad.abs().sum() > 0
