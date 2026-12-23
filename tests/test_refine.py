"""The clean-up network on the exemplar patches keeps the guarantees: regions made apart agree where they overlap,
the same call gives the same output, and nothing changes far from the origin."""
import numpy as np
import pytest
import torch

from texsynth.refine import Refiner, prepare, refine_region


def _exemplar(kind, quilt=False):
    rng = np.random.default_rng(0)
    H = W = 256
    y, x = np.mgrid[:H, :W]
    if kind == "bricks":                     # running bond, 32 x 16 px, 2 px joints
        row = y // 16
        joint = ((y % 16) < 2) | (((x + 16 * (row % 2)) % 32) < 2)
        rgb = np.where(joint[..., None], 0.8, 0.45 + 0.1 * rng.random((H, W, 1)))
        rgb = rgb * np.array([1.0, 0.6, 0.5]) + 0.05 * rng.random((H, W, 3))
        h = np.where(joint, 0.2, 0.7) + 0.05 * rng.random((H, W))
    else:                                     # blobs: no lattice
        f = np.fft.irfft2(np.fft.rfft2(rng.random((H, W))) * np.exp(-((np.fft.fftfreq(H)[:, None] ** 2
                          + np.fft.rfftfreq(W)[None] ** 2) * 2000)), s=(H, W))
        f = (f - f.min()) / (f.max() - f.min())
        rgb = np.stack([f, f * 0.8, 1 - f], 2)
        h = f
    p = prepare(rgb.astype(np.float32).clip(0, 1), h.astype(np.float32).clip(0, 1))
    return dict(p, quilt=p["quilt"] and quilt)     # the networks' tests: cross-faded copies, as they were trained on


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = Refiner(4, 16, dilations=(1, 2, 4, 2, 1)).eval()
    with torch.no_grad():                    # a real residual (the network starts at zero, which proves nothing)
        m.out.weight.normal_(0, 0.05)
    return m


@pytest.mark.parametrize("kind", ["bricks", "blobs"])
@pytest.mark.parametrize("x0", [0, 10 ** 6 + 7, 2 ** 40 + 3])
def test_seam(model, kind, x0):
    p = _exemplar(kind)
    a = refine_region(model, p, 7, x0, x0, 80, 64)
    b = refine_region(model, p, 7, x0 + 40, x0 + 24, 80, 64)
    np.testing.assert_allclose(a[24:, 40:], b[:40, :40], atol=1e-5)
    assert np.abs(a - refine_region(None, p, 7, x0, x0, 80, 64)).max() > 1e-3     # the network did something


@pytest.mark.parametrize("kind", ["bricks", "blobs"])
def test_determinism_and_far(model, kind):
    p = _exemplar(kind)
    a = refine_region(model, p, 7, 2 ** 40, -2 ** 40, 64, 64)
    np.testing.assert_array_equal(a, refine_region(model, p, 7, 2 ** 40, -2 ** 40, 64, 64))
    whole = refine_region(model, p, 7, 2 ** 40, -2 ** 40, 128, 128)
    for oy in (0, 64):
        for ox in (0, 64):
            t = refine_region(model, p, 7, 2 ** 40 + ox, -2 ** 40 + oy, 64, 64)
            d = np.abs(np.round(t * 255) - np.round(whole[oy:oy + 64, ox:ox + 64] * 255))
            assert d.max() <= 1 and (d > 0).mean() < 1e-3


def test_starts_as_patches():
    p = _exemplar("bricks")
    m = Refiner(4, 16, dilations=(1, 2, 1)).eval()
    np.testing.assert_allclose(refine_region(m, p, 3, 5, 9, 48, 40), refine_region(None, p, 3, 5, 9, 48, 40), atol=1e-6)


@pytest.fixture(scope="module")
def selector():
    from texsynth.refine import Selector
    torch.manual_seed(0)
    m = Selector(4, 16, dilations=(1, 2, 4, 2, 1)).eval()
    with torch.no_grad():
        m.out.weight.normal_(0, 0.3)
    return m


@pytest.mark.parametrize("kind", ["bricks", "blobs"])
@pytest.mark.parametrize("x0", [0, 10 ** 6 + 7, 2 ** 40 + 3])
def test_selector_seam(selector, kind, x0):
    p = _exemplar(kind)
    a = refine_region(selector, p, 7, x0, x0, 80, 64)
    b = refine_region(selector, p, 7, x0 + 40, x0 + 24, 80, 64)
    np.testing.assert_allclose(a[24:, 40:], b[:40, :40], atol=1e-5)
    assert np.abs(a - refine_region(None, p, 7, x0, x0, 80, 64)).max() > 1e-3
    np.testing.assert_array_equal(a, refine_region(selector, p, 7, x0, x0, 80, 64))


def test_selector_starts_as_patches():
    from texsynth.refine import Selector
    p = _exemplar("bricks")                                # cross-faded copies: what the selector chooses among
    m = Selector(4, 16, dilations=(1, 2, 1)).eval()
    np.testing.assert_allclose(refine_region(m, p, 3, 5, 9, 48, 40)[..., :3], refine_region(None, p, 3, 5, 9, 48, 40)[..., :3], atol=1e-5)


def test_quilted_patches_skip_the_selector():
    """Copies on min-cost seams are already one copy per pixel: the selector is not run on them."""
    from texsynth.refine import Selector
    p = _exemplar("bricks", quilt=True)
    assert p["quilt"]
    m = Selector(4, 16, dilations=(1, 2, 1)).eval()
    a = refine_region(m, p, 3, 1_000_005, 9, 48, 40)
    assert np.array_equal(a, refine_region(None, p, 3, 1_000_005, 9, 48, 40))
    q = dict(p, quilt=False)
    assert not np.array_equal(a, refine_region(None, q, 3, 1_000_005, 9, 48, 40))     # the seams changed something
