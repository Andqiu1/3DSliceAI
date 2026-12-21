"""Exemplar patches on a hashed grid (texsynth.patches): seams, determinism, far offsets, lattice alignment."""
import numpy as np
import pytest

from texsynth.patches import find_lattice, patch_region


def _exemplar(seed=0, n=256, c=4):
    return np.random.default_rng(seed).random((n, n, c)).astype(np.float32)


def _bond(x, y, bw=40, bh=16, joint=3):
    """A running bond, defined everywhere, with integer lattice vectors (40, 0) and (20, 16)."""
    row = np.floor_divide(y, bh)
    xs = x + (row % 2) * (bw // 2)
    img = 0.3 + 0.4 * (xs % bw) / bw
    img = np.where((y % bh < joint) | (xs % bw < joint), 0.9, img)
    return np.repeat(img[..., None], 3, axis=2).astype(np.float32)


def _running_bond(n=320):
    y, x = np.mgrid[0:n, 0:n]
    return _bond(x, y)


BOND = ((40.0, 0.0), (20.0, 16.0))


@pytest.mark.parametrize("lattice", [(), ((40.0, 0.0),), BOND])
@pytest.mark.parametrize("origin", [(0, 0), (-12345, 678), (2**40 + 7, -(2**41) + 3)])
def test_overlapping_regions_agree_exactly(lattice, origin):
    ex = _exemplar()
    x0, y0 = origin
    big = patch_region(ex, 7, x0, y0, 200, 180, lattice=lattice, size=64, margin=12)
    part = patch_region(ex, 7, x0 + 37, y0 + 51, 90, 77, lattice=lattice, size=64, margin=12)
    assert np.array_equal(big[51:51 + 77, 37:37 + 90], part)


def test_deterministic_and_seed_dependent():
    ex = _exemplar()
    a = patch_region(ex, 3, 1000, 2000, 96, 96, size=64, margin=12)
    assert np.array_equal(a, patch_region(ex, 3, 1000, 2000, 96, 96, size=64, margin=12))
    assert not np.array_equal(a, patch_region(ex, 4, 1000, 2000, 96, 96, size=64, margin=12))


def test_weights_sum_to_one():
    ex = np.full((128, 128, 2), 0.37, np.float32)
    out = patch_region(ex, 1, -500, 900, 150, 150, size=48, margin=12, preserve=0.0)
    assert np.allclose(out, 0.37, atol=1e-6)


def test_cells_copy_the_exemplar():
    """Away from the cross-fades every pixel is an exemplar pixel."""
    ex = _exemplar(c=3)
    out = patch_region(ex, 2, 0, 0, 256, 256, size=64, margin=4)
    flat = {tuple(np.round(p, 5)) for p in ex.reshape(-1, 3)}
    hits = np.array([[tuple(np.round(out[y, x], 5)) in flat for x in range(0, 256, 5)] for y in range(0, 256, 5)])
    assert hits.mean() > 0.6


@pytest.mark.parametrize("origin", [(1000, 3000), (2**40 + 3, -(2**39) + 11)])
def test_a_periodic_exemplar_continues_exactly(origin):
    """With integer lattice vectors every copy lines up, so the texture is the exemplar's periodic extension."""
    x0, y0 = origin
    out = patch_region(_running_bond(), 5, x0, y0, 160, 160, lattice=BOND, size=80, margin=12, preserve=0.0)
    y, x = np.mgrid[0:160, 0:160]
    assert np.allclose(out, _bond(x + x0, y + y0), atol=1e-5)


def test_find_lattice_on_a_running_bond():
    lat = find_lattice(_running_bond())
    assert len(lat) == 2
    # the found basis spans the true lattice: (40, 0) and (20, 32) up to sign and reduction
    A = np.array(lat).T
    for v in BOND:
        c = np.linalg.solve(A, np.array(v))
        assert np.allclose(c, np.round(c), atol=0.05)


def test_find_lattice_on_noise_finds_nothing():
    assert find_lattice(np.random.default_rng(3).random((256, 256, 3))) == ()


def test_lattice_for_falls_back_to_axis_pitches():
    """Courses of irregular bricks have no 2-D lattice, but their rows still line up across cells."""
    from texsynth import patches
    rgb = _running_bond()
    orig = patches.find_lattice
    try:
        patches.find_lattice = lambda rgb: ()
        lat = patches.lattice_for(rgb)
    finally:
        patches.find_lattice = orig
    assert len(lat) == 2, "the axis pitches and the stagger of a running bond are found"
    A = np.array(lat).T
    for v in BOND:          # the vectors span the true lattice
        c = np.linalg.solve(A, np.array(v))
        assert np.allclose(c, np.round(c), atol=0.05)


def test_a_stagger_near_half_is_taken_as_half(monkeypatch):
    """The course-to-course measurement reads half bonds a little low, and the error grows with every course
    between a cell and its source: a stagger near half a brick becomes exactly half, others are kept."""
    from texsynth import patches, pitch
    rgb = np.zeros((256, 256, 3))
    for bond, want in ((0.46, 20.0), (0.5, 20.0), (0.54, 20.0), (0.33, 13.2)):
        monkeypatch.setattr(pitch, "lattice_params", lambda rgb, b=bond: (40.0, 16.0, b, 0, 1.0, 1.0))
        lat = patches.lattice_for(rgb)
        assert lat[0] == (40.0, 0.0) and lat[1] == pytest.approx((want, 16.0))
    # courses that run vertically
    monkeypatch.setattr(pitch, "lattice_params", lambda rgb: (40.0, 16.0, 0.46, 1, 1.0, 1.0))
    assert patches.lattice_for(rgb) == ((40.0, 8.0), (0.0, 16.0))


def test_flatten_height_removes_slow_swells():
    from texsynth.patches import flatten_height
    y, x = np.mgrid[0:256, 0:256]
    fine = 0.1 * np.sin(2 * np.pi * x / 8.0)
    h = 0.5 + 0.4 * np.sin(2 * np.pi * y / 256.0) + fine
    f = flatten_height(h, 16)
    assert np.std(f - fine - f.mean()) < 0.05 and abs(np.std(f) - np.std(fine)) < 0.02


@pytest.mark.parametrize("origin", [(0, 0), (2**40 + 7, -(2**41) + 3)])
def test_height_blend_keeps_the_guarantees(origin):
    ex = _exemplar()
    x0, y0 = origin
    kw = dict(size=64, margin=12, height_blend=0.05)
    big = patch_region(ex, 7, x0, y0, 200, 180, **kw)
    part = patch_region(ex, 7, x0 + 37, y0 + 51, 90, 77, **kw)
    assert np.array_equal(big[51:51 + 77, 37:37 + 90], part)
    flat = np.full((128, 128, 2), 0.37, np.float32)
    assert np.allclose(patch_region(flat, 1, x0, y0, 100, 100, **kw), 0.37, atol=1e-6)
    out = patch_region(_running_bond(), 5, x0, y0, 160, 160, lattice=BOND, size=80, margin=12, height_blend=0.05)
    y, x = np.mgrid[0:160, 0:160]
    assert np.allclose(out, _bond(x + x0, y + y0), atol=1e-5)


def test_height_blend_lets_the_higher_patch_win():
    """In a cross-fade between a high and a low patch, the high one shows almost alone."""
    ex = np.zeros((256, 256, 2), np.float32)
    ex[:, :128] = (0.9, 0.9)          # left half high and bright, right half low and dark
    ex[:, 128:] = (0.1, 0.1)
    soft = patch_region(ex, 3, 0, 0, 256, 256, size=64, margin=16, preserve=0.0)
    hard = patch_region(ex, 3, 0, 0, 256, 256, size=64, margin=16, height_blend=0.02)
    mixed = lambda o: np.mean((o[..., 0] > 0.15) & (o[..., 0] < 0.85))
    assert mixed(hard) < 0.3 * mixed(soft)


def test_planks_get_only_their_row_spacing():
    """Rows of planks 40 px tall whose grain runs along them: any shift along the rows keeps the grain, so the only
    period is across them. A second vector from the basis reduction would lie on the grain ridge and shift the rows
    at every seam."""
    r = np.random.default_rng(4)
    # grain: streaks along the rows that change slowly along them (as wood does), the same in every plank
    streaks = r.random((40, 512 + 64))
    k = np.exp(-0.5 * (np.arange(-32, 33) / 12.0) ** 2)
    streaks = np.stack([np.convolve(row, k / k.sum(), mode="valid")[:512] for row in streaks])
    y, x = np.mgrid[0:512, 0:512]
    img = 0.35 + 0.5 * streaks[y % 40, x]
    img = np.where(y % 40 < 3, 0.05, img)                # the dark gaps between planks
    lat = find_lattice(np.repeat(img[..., None], 3, axis=2))
    assert len(lat) == 1 and abs(lat[0][0]) < 1.0 and abs(abs(lat[0][1]) - 40.0) < 1.0
