"""Drawing from an example colour photo + normal map: height rebuilt from the normals, relief turned the right way up,
normals as steep as the example's, code refined on colour and height; seams stay exact throughout."""
import numpy as np
import pytest
import torch

from texsynth.fit import fit_code
from texsynth.maps import (exemplar_height, generate_maps, height_from_normal, normal_guide, normal_tilt,
                           strength_for_tilt, _pooled_corr)
from texsynth.model import GenConfig, Generator
from texsynth.normals import encode_normals, normals_from_height

torch.manual_seed(0)
MODEL = Generator(GenConfig(out_ch=4)).eval()            # random weights: guarantees must hold for ANY weights


def periodic_height(n=128, seed=0):
    """A smooth tileable height field (n, n): a few random low-frequency waves."""
    r = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n] * (2 * np.pi / n)
    h = np.zeros((n, n))
    for _ in range(12):
        kx, ky = r.integers(-6, 7, 2)
        h += r.normal() * np.cos(kx * x + ky * y + r.uniform(0, 2 * np.pi))
    return h


def normal_map_of(h, strength=1.0):
    """The OpenGL normal map (n, n, 3) float in [0, 1] of a tileable height, with wrap-around at the edges."""
    p = torch.from_numpy(np.pad(h, 1, mode="wrap"))
    return encode_normals(normals_from_height(p, strength)).permute(1, 2, 0).numpy()


def test_height_from_normal_recovers_the_height():
    h = periodic_height() * 3.0
    got = height_from_normal(normal_map_of(h))
    err = (got - got.mean()) - (h - h.mean())
    assert np.abs(err).max() < 1e-3 * np.abs(h).max()


def test_normals_of_the_rebuilt_height_give_the_map_back():
    nm = normal_map_of(periodic_height(seed=3) * 5.0)
    again = normal_map_of(height_from_normal(nm))
    assert np.abs(again - nm).max() < 1e-4


def test_height_from_normal_accepts_uint8_maps():
    h = periodic_height(seed=4) * 4.0
    nm8 = (normal_map_of(h) * 255 + 0.5).astype(np.uint8)
    got = height_from_normal(nm8)
    assert np.corrcoef(got.ravel(), h.ravel())[0, 1] > 0.99


def test_strength_for_tilt_reaches_the_tilt():
    h = exemplar_height(periodic_height(seed=5)).numpy()
    for target in (3.0, 15.0, 40.0):
        s = strength_for_tilt(h, target)
        nm = encode_normals(normals_from_height(torch.from_numpy(h), s)).permute(1, 2, 0).numpy()
        assert abs(normal_tilt(nm) - target) < 0.01


def test_height_transform_is_applied_and_keeps_seams():
    a, b = -0.7, 0.9
    plain = generate_maps(MODEL, 3, 500, -200, 90, 80)
    moved = generate_maps(MODEL, 3, 500, -200, 90, 80, height_transform=(a, b))
    want = np.clip(a * plain["height"] / 65535.0 + b, 0, 1)
    assert np.abs(moved["height"] / 65535.0 - want).max() < 2e-4
    o = 2**40 + 9
    p = generate_maps(MODEL, 3, o, o, 120, 100, height_transform=(a, b))
    q = generate_maps(MODEL, 3, o + 40, o + 30, 110, 90, height_transform=(a, b))
    for k in ("diffuse", "height", "normal"):
        assert np.abs(p[k][30:100, 40:120].astype(np.int64) - q[k][:70, :80].astype(np.int64)).max() <= 1, k


def test_guide_turns_upside_down_relief_the_right_way():
    """An example whose bright parts stand high, against generated maps whose bright parts stand low (or the
    reverse): the guide flips the generated height, and only then."""
    from texsynth.color import STATS_ORIGIN, STATS_SIZE
    from texsynth.region import generate_region_float
    f = generate_region_float(MODEL, 1, STATS_ORIGIN, STATS_ORIGIN, STATS_SIZE, STATS_SIZE)
    rgb = f[:3].permute(1, 2, 0).clamp(0, 1).numpy()
    lum_ = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    r_gen = _pooled_corr(rgb, f[3].numpy())
    for sign in (1.0, -1.0):
        hh = sign * lum_                                   # example relief: high where bright (or where dark)
        nm = normal_map_of(np.asarray(hh), 4.0)
        g = normal_guide(MODEL, 1, (rgb * 255).astype(np.uint8), nm, height=hh)
        want_flip = abs(r_gen) >= 0.1 and np.sign(r_gen) != np.sign(sign)
        assert g["flipped"] == want_flip
        assert (g["height_transform"][0] < 0) == want_flip
        assert abs(g["tilt_example"] - normal_tilt(nm)) < 1e-9
    g = normal_guide(MODEL, 1, None, nm, height=hh)           # without a photo it never flips
    assert not g["flipped"]


def test_fit_code_moves_the_code_and_keeps_regions_seamless():
    pytest.importorskip("torchvision")
    torch.manual_seed(2)
    model = Generator(GenConfig(out_ch=4, embed_dim=8)).eval()
    rgb = (np.random.default_rng(0).random((160, 160, 3)) * 255).astype(np.uint8)
    hgt = np.random.default_rng(1).random((160, 160)).astype(np.float32)
    code0 = torch.zeros(1, 8)
    code = fit_code(model, 4, code0, rgb, hgt, steps=2, batch=2, patch=136)
    assert code.shape == (1, 8) and torch.isfinite(code).all() and (code - code0).abs().max() > 0
    a = generate_maps(model, 4, 10**6, 0, 70, 60, code=code)
    b = generate_maps(model, 4, 10**6 + 20, 10, 70, 60, code=code)
    for k in ("diffuse", "height", "normal"):
        assert np.abs(a[k][10:, 20:].astype(np.int64) - b[k][:50, :50].astype(np.int64)).max() <= 1, k
