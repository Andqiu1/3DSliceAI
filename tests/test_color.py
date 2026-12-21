import numpy as np
import torch

from texsynth.color import match_transform, apply_transform, color_transform
from texsynth.model import GenConfig, Generator
from texsynth.region import generate_region_float


def test_match_transform_gives_the_target_mean_and_covariance():
    r = np.random.default_rng(0)
    g = r.random((20000, 3)) * 0.3 + 0.2
    M = np.array([[1.2, 0.1, 0.0], [0.0, 0.8, 0.2], [0.1, 0.0, 1.1]])
    e = np.einsum("ij,nj->ni", M, g) + 0.1
    A, b = match_transform(g, e)
    y = np.einsum("ij,nj->ni", A, g) + b
    assert np.abs(y.mean(0) - e.mean(0)).max() < 1e-9
    assert np.abs(np.cov(y, rowvar=False) - np.cov(e, rowvar=False)).max() < 1e-4


def test_match_transform_caps_the_gain_of_a_flat_sample():
    g = np.full((1000, 3), 0.5) + np.random.default_rng(1).normal(0, 1e-4, (1000, 3))
    e = np.random.default_rng(2).random((1000, 3))
    A, _ = match_transform(g, e, max_gain=4.0)
    assert np.linalg.eigvalsh((A + A.T) / 2).max() <= 4.0 + 1e-9


def test_colour_correction_keeps_the_seam_guarantee():
    """The correction is the same affine map at every pixel, so overlapping regions still agree exactly."""
    m = Generator(GenConfig(n_textures=1, embed_dim=16, widths=(24, 16, 12), coarse=((4, 4),))).eval()
    code = torch.randn(16)
    ex = (np.random.default_rng(3).random((64, 64, 3)) * 0.4 + np.array([0.5, 0.3, 0.2]) * 0.8 * 255).astype(np.uint8)
    ct = color_transform(m, 5, ex, code=code)
    for o in (0, 2**50 + 3):
        a = generate_region_float(m, 5, o + 3, o - 5, 120, 90, code=code, color=ct)
        b = generate_region_float(m, 5, o + 50, o + 21, 130, 100, code=code, color=ct)
        pa, pb = a[:, 26:85, 47:123], b[:, :59, :73]
        assert pa.shape == pb.shape and (pa - pb).abs().max().item() < 1e-5
    plain = generate_region_float(m, 5, 0, 0, 64, 64, code=code)
    fixed = generate_region_float(m, 5, 0, 0, 64, 64, code=code, color=ct)
    target = ex.reshape(-1, 3).mean(0) / 255
    assert np.abs(fixed.mean((1, 2)).numpy() - target).mean() < np.abs(plain.mean((1, 2)).numpy() - target).mean()


def test_apply_transform_is_pointwise_and_clamped():
    x = torch.rand(3, 8, 8)
    A, b = np.eye(3) * 3.0, np.array([0.5, -2.0, 0.0])
    y = apply_transform(x, A, b)
    assert y.min() >= 0 and y.max() <= 1
    assert torch.allclose(y[:, 2, 3], (torch.tensor(A, dtype=torch.float32) @ x[:, 2, 3] + torch.tensor(b, dtype=torch.float32)).clamp(0, 1))
