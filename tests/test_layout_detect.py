"""Automatic lattice choice (texsynth.layout_detect) on synthetic photos whose layout is known."""
import numpy as np
import pytest

from texsynth import layout_detect as ld
from texsynth.noise import param_lattice_field


def _photo(params, n=768, seed=5, alternate=False, jitter=None):
    """A wall drawn from a lattice: each piece one random grey, dark joints, a little noise."""
    f = param_lattice_field(seed, 0, 0, n, n, params, stride=1).numpy()
    v = 0.5 + 0.12 * np.tanh(f[0] / 2)
    if alternate:
        v = 0.5 + 0.25 * f[1] / max(np.abs(f[1]).max(), 1e-9)
    joint = np.minimum(f[4] if params[4] else np.inf, f[5] if params[5] else np.inf) * 12 < 2.0
    g = np.where(joint, 0.15, v) + 0.02 * np.random.default_rng(seed).standard_normal((n, n))
    return np.repeat(g.clip(0, 1)[..., None], 3, 2)


@pytest.fixture(autouse=True)
def _narrow(monkeypatch):
    monkeypatch.setattr(ld, "MIN_W", 45.0)                   # a narrower size search keeps the tests quick
    monkeypatch.setattr(ld, "MAX_W", 75.0)
    monkeypatch.setattr(ld, "FINE", 384)


@pytest.mark.parametrize("params, kind", [((180, 60, 0, 0, 1, 1, 5), 1),     # herringbone at 45 degrees
                                          ((120, 60, 0, 0, 1, 1, 2), 2)])    # basketweave, not its 60 px grid
def test_patterned_layouts_are_found(params, kind):
    p, info = ld.detect(_photo(params))
    assert info["reason"] == "patterned layout", info
    assert int(p[6]) % 4 == kind and int(p[6]) // 4 % 2 == int(params[6]) // 4 % 2
    assert abs(np.log(p[1] / params[1])) < 0.12


def test_a_plain_running_bond_stays_a_grid():
    p, info = ld.detect(_photo((150, 55, 0.5, 0, 1, 1)))
    assert info["reason"] == "grid", info
    assert abs(p[0] - 150) < 8 and abs(p[1] - 55) < 4 and abs(p[2] - 0.5) < 0.05


def test_alternating_tiles_get_the_chequerboard():
    p, info = ld.detect(_photo((128, 64, 0, 0, 1, 1, 8), alternate=True))
    assert info["reason"] == "chequerboard" and int(p[6]) == 8, info


def test_pieces_of_varying_size_get_no_lattice():
    """Courses of stones whose lengths vary from 60 to 200 px: their joints do not keep repeating."""
    rng = np.random.default_rng(3)
    n = 768
    img = np.full((n, n), 0.5)
    for y0 in range(0, n, 64):
        x = int(rng.integers(0, 100)) - 100
        while x < n:
            w = int(rng.integers(60, 200))
            img[y0 + 3:y0 + 61, max(x + 3, 0):max(min(x + w - 3, n), 0)] = 0.45 + 0.2 * rng.random()
            img[y0:y0 + 64, max(x, 0):max(min(x + 3, n), 0)] = 0.15
            x += w
        img[y0:y0 + 3] = 0.15
    img += 0.02 * rng.standard_normal((n, n))
    p, info = ld.detect(np.repeat(img.clip(0, 1)[..., None], 3, 2))
    assert not any(p[:2]) or not (p[4] and p[5]), info        # no grid: nothing, or rows of courses only
