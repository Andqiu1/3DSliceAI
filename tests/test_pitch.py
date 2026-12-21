"""The pitch estimator finds brick, tile and plank spacing, and does not invent it in noise."""
import numpy as np
import pytest

from texsynth.pitch import estimate


def bricks(w, h, bond, mortar=4, n=1024, seed=0):
    """Grey-scale brick wall: courses of height h, bricks of width w, each course shifted by bond * w."""
    rng = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:n, 0:n]
    row = yy // h
    xs = xx + (row * int(round(bond * w)))
    col = xs // w
    tone = 0.45 + 0.3 * rng.rand(n // h + 2, n // w + 4)[row % (n // h + 2), col % (n // w + 4)]
    mortar_px = ((yy % h) < mortar) | ((xs % w) < mortar)
    g = np.where(mortar_px, 0.25, tone) + 0.03 * rng.randn(n, n)
    return np.repeat(g[..., None], 3, axis=2)


@pytest.mark.parametrize("w,h,bond", [(96, 96, 0.0), (128, 32, 0.5), (120, 40, 0.5), (120, 40, 1 / 3), (200, 60, 0.0)])
def test_finds_the_pitch_not_a_multiple_of_it(w, h, bond):
    """A perfect grid scores the same at p, 2p, 3p ...; the smallest one must be returned (within 3%)."""
    r = estimate(bricks(w, h, bond))
    for axis, true in (("x", w), ("y", h)):
        assert r[axis]["kind"] == "strong", (axis, r[axis])
        assert abs(r[axis]["pitch"] / true - 1) < 0.03, (axis, true, r[axis])


def test_line_positions_are_found():
    """The phase is where the joints are: vertical lines at phase + k * pitch hit the mortar of a course."""
    r = estimate(bricks(128, 32, 0.0, mortar=6))
    for axis in "xy":
        assert r[axis]["phase"] is not None
    # mortar occupies [0, 6) of every cell, centre at 3
    for axis, p in (("x", 128), ("y", 32)):
        d = (r[axis]["phase"] - 3) % p
        assert min(d, p - d) < 4


def test_stripes_have_a_pitch_along_one_axis_only():
    n = 1024
    y = np.arange(n)[:, None]
    img = 0.5 + 0.3 * ((y // 70) % 2) + 0.03 * np.random.RandomState(1).randn(n, n)
    r = estimate(np.repeat(img[..., None], 3, axis=2))
    # an edge every 70 px (dark to light, light to dark), so the pitch of the edges is 70
    assert r["y"]["kind"] == "strong" and abs(r["y"]["pitch"] / 70 - 1) < 0.03
    assert r["x"]["kind"] != "strong"


def test_smooth_noise_has_no_strong_pitch():
    rng = np.random.RandomState(3)
    fy, fx = np.fft.fftfreq(1024)[:, None], np.fft.fftfreq(1024)[None, :]
    g = np.fft.ifft2(np.fft.fft2(rng.randn(1024, 1024)) * np.exp(-(fx ** 2 + fy ** 2) / (2 * 0.03 ** 2))).real
    g = (g - g.min()) / (g.max() - g.min())
    r = estimate(np.repeat(g[..., None], 3, axis=2))
    for axis in "xy":
        assert r[axis]["kind"] != "strong", r[axis]


def test_lattice_params_bond_and_strength():
    """Running bond gives 1/2, third bond 1/3, stacked tiles 0; strength 1 on a clear pitch, 0 where there is none."""
    from texsynth.pitch import lattice_params
    px, py, bond, vert, sx, sy = lattice_params(bricks(120, 40, 0.5))
    assert abs(px / 120 - 1) < 0.03 and abs(py / 40 - 1) < 0.03 and abs(bond - 0.5) < 0.03 and vert == 0 and sx == sy == 1.0
    assert abs(lattice_params(bricks(120, 40, 1 / 3))[2] - 1 / 3) < 0.04
    assert lattice_params(bricks(96, 96, 0.0))[2] == 0.0
    n = 1024
    stripes = 0.5 + 0.3 * ((np.arange(n)[:, None] // 70) % 2) + 0.03 * np.random.RandomState(1).randn(n, n)
    px, py, bond, vert, sx, sy = lattice_params(np.repeat(stripes[..., None], 3, axis=2))
    assert px == 0.0 and sx == 0.0 and abs(py / 70 - 1) < 0.03 and sy == 1.0 and bond == 0.0


def test_rotated_wall_is_found_in_vertical_mode():
    """The same wall turned 90 degrees: the bond is found along the other axis (vert = 1) with swapped pitches."""
    from texsynth.pitch import lattice_params
    wall = np.ascontiguousarray(np.rot90(bricks(120, 40, 0.5), 1))
    px, py, bond, vert, sx, sy = lattice_params(wall)
    assert vert == 1 and abs(bond - 0.5) < 0.03 and abs(px / 40 - 1) < 0.03 and abs(py / 120 - 1) < 0.03


def speckled_bricks(w, h, bond, n=1024, seed=0, speckle=0.25, joint=0.12):
    """Running or stack bond whose head joints are faint thin lines under strong per-pixel speckle (like
    brick_wall_12): bed joints are clear, head joints barely stand out from the grain."""
    rng = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:n, 0:n]
    row = yy // h
    xs = xx + row * int(round(bond * w))
    bed = (yy % h) < 5
    head = (xs % w) < 3
    g = 0.6 + speckle * (rng.rand(n, n) > 0.85) - 0.3 * bed - joint * (head & ~bed) + 0.02 * rng.randn(n, n)
    return np.repeat(np.clip(g, 0, 1)[..., None], 3, axis=2)


def test_brick_length_and_running_bond_found_course_by_course_under_speckle():
    """Single pixel lines are too noisy here; averaging each course first finds the brick length and the stagger."""
    from texsynth.pitch import lattice_params
    img = speckled_bricks(126, 47, 0.5)
    r = estimate(img)
    assert r["y"]["kind"] == "strong" and abs(r["y"]["pitch"] / 47 - 1) < 0.03
    assert r["x"]["kind"] != "none" and abs(r["x"]["pitch"] / 126 - 1) < 0.03, r["x"]
    px, py, bond, vert, sx, sy = lattice_params(img, r)
    assert vert == 0 and abs(bond - 0.5) < 0.06 and sx > 0, (px, py, bond, vert, sx, sy)


def test_course_search_does_not_return_half_the_brick_length():
    """Long bricks in running bond: half the length scores well through the 2p term; it must not be picked."""
    from texsynth.pitch import course_pitch, luminance
    img = speckled_bricks(190, 64, 0.5, joint=0.3, speckle=0.1)
    r = estimate(img)
    p, s, ok = course_pitch(luminance(img), r["y"]["pitch"], r["y"]["phase"])
    assert ok and abs(p / 190 - 1) < 0.03, (p, s)


POLYHAVEN = __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "assets", "polyhaven")


def _exemplar(name):
    import os
    from PIL import Image
    p = os.path.join(POLYHAVEN, f"{name}_diff.png")
    if not os.path.exists(p):
        pytest.skip(f"{name} not downloaded (scripts/fetch_polyhaven.py)")
    return np.asarray(Image.open(p).convert("RGB")).astype(np.float64) / 255


@pytest.mark.parametrize("name", ["denim_fabric_06", "denmin_fabric_02", "hessian_380"])
def test_fine_weaves_get_no_lattice(name):
    """Real fabrics repeat every 3-7 px; the comb finds a multiple of that (12-21 px) whose folded edge profile is
    nearly flat.  Given to the generator such a lattice draws bricks instead of tiny dots, so it must be dropped."""
    from texsynth.pitch import lattice_params
    assert lattice_params(_exemplar(name))[4:] == (0.0, 0.0)


@pytest.mark.parametrize("name,length", [("factory_brick", 190), ("brick_wall_12", 126)])
def test_staggered_walls_keep_their_stagger(name, length):
    """These running-bond walls lost their brick length (and with it the stagger) to noisy single pixel lines."""
    from texsynth.pitch import lattice_params
    px, py, bond, vert, sx, sy = lattice_params(_exemplar(name))
    assert abs(px / length - 1) < 0.04 and sx > 0 and vert == 0 and abs(bond - 0.5) < 0.05, (px, py, bond, vert, sx, sy)


def test_brick_length_without_a_measurable_stagger_is_dropped():
    """Courses with randomly placed head joints: a brick length may be found, but without a stagger it would line
    up the joints of every course, so lattice_params keeps only the courses."""
    from texsynth.pitch import lattice_params
    n, w, h = 1024, 120, 40
    rng = np.random.RandomState(5)
    yy, xx = np.mgrid[0:n, 0:n]
    row = yy // h
    shift = rng.randint(0, w, size=n // h + 1)[row]               # random offset per course
    xs = xx + shift
    g = 0.6 + 0.08 * rng.rand(n // h + 1, n // w + 3)[row, xs // w] - 0.3 * ((yy % h) < 4) - 0.3 * ((xs % w) < 4)
    img = np.repeat(np.clip(g + 0.02 * rng.randn(n, n), 0, 1)[..., None], 3, axis=2)
    px, py, bond, vert, sx, sy = lattice_params(img)
    assert abs(py / h - 1) < 0.03 and sy > 0
    assert bond == 0.0 and (sx == 0.0 or estimate(img)["x"]["method"] == "image")


def test_few_repeats_must_show_in_brightness():
    """A pitch that repeats fewer than FEW_REPEATS times across the photo is dropped unless the brightness itself
    repeats at that pitch: four repeats of edges alone drew large invented blocks on carpets and sand."""
    from texsynth.pitch import FEW_REPEATS, MIN_LUM_CORR, lattice_params, lum_corr_at
    r = np.random.default_rng(0)
    y, x = np.mgrid[0:1024, 0:1024]
    wave = 0.5 + 0.4 * np.sin(2 * np.pi * x / 256.0)                 # repeats every 256 px: 4 times
    noise = r.random((1024, 1024))
    assert lum_corr_at(wave, "x", 256) > 0.9 and abs(lum_corr_at(noise, "x", 256)) < 0.05
    est = {"x": {"kind": "strong", "pitch": 256.0, "phase": 0.0}, "y": {"kind": "none", "pitch": 0.0, "phase": 0.0}}
    keep = lattice_params(np.repeat(wave[..., None], 3, axis=2), est=est)
    drop = lattice_params(np.repeat(noise[..., None], 3, axis=2), est=est)
    assert keep[0] == 256.0 and keep[4] == 1.0
    assert drop[0] == 0.0 and drop[4] == 0.0
    many = {"x": {"kind": "strong", "pitch": 100.0, "phase": 0.0}, "y": {"kind": "none", "pitch": 0.0, "phase": 0.0}}
    assert lattice_params(np.repeat(noise[..., None], 3, axis=2), est=many)[0] == 100.0   # 10 repeats: not tested
    assert 1024 / 256 < FEW_REPEATS and MIN_LUM_CORR > 0
