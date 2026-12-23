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


def _lined(n=320, vx=(), hy=(), seed=3):
    """Noise in [0, 0.5] with bright lines (value 1) at columns vx and rows hy, two px wide."""
    ex = 0.5 * np.random.default_rng(seed).random((n, n, 3)).astype(np.float32)
    for x in vx:
        ex[:, x:x + 2] = 1.0
    for y in hy:
        ex[y:y + 2, :] = 1.0
    return ex


def test_find_lines_finds_a_long_line_and_not_noise():
    from texsynth.patches import find_lines
    assert find_lines(_lined(vx=(150,)))["vertical"] in ([150], [151])
    assert find_lines(_lined(vx=(150,)))["horizontal"] == []
    assert find_lines(_lined(hy=(90,)))["horizontal"] in ([90], [91])
    assert find_lines(_lined()) == {"vertical": [], "horizontal": []}
    spot = _lined()
    spot[100:140, 200:202] = 1.0            # a short mark is not a line
    assert find_lines(spot)["vertical"] == []


def test_lines_for_leaves_lattice_lines_alone():
    from texsynth.patches import lines_for
    ex = _lined(vx=(150,), hy=(90,))
    assert lines_for(ex, ()) != ((), ())
    assert lines_for(ex, ((40.0, 0.0), (20.0, 16.0))) == ((), ())
    v, h = lines_for(ex, ((0.0, 40.0),))     # rows of planks: their lines across are the lattice's
    assert v and not h
    v, h = lines_for(ex, ((40.0, 0.0),))
    assert h and not v


@pytest.mark.parametrize("lines", [((151,), ()), ((), (91,)), ((151,), (91,))])
@pytest.mark.parametrize("origin", [(0, 0), (2**40 + 7, -(2**41) + 3)])
def test_lines_keep_seams_and_determinism(lines, origin):
    ex = _lined(vx=(151,), hy=(91,))
    x0, y0 = origin
    kw = dict(size=96, margin=16, lines=lines)
    a = patch_region(ex, 5, x0, y0, 300, 260, **kw)
    b = patch_region(ex, 5, x0 + 97, y0 + 61, 250, 230, **kw)
    assert np.array_equal(a[61:, 97:], b[:199, :203])
    assert np.array_equal(a, patch_region(ex, 5, x0, y0, 300, 260, **kw))
    assert not np.array_equal(a, patch_region(ex, 6, x0, y0, 300, 260, **kw))


@pytest.mark.parametrize("both", [False, True])
def test_a_line_is_never_cut_short(both):
    """Every column that shows the vertical line shows it as strongly from top to bottom (a column in a cross-fade
    between strips shows it fainter, but all the way), and some column shows it fully."""
    ex = _lined(vx=(151,), hy=(91,) if both else ())

    def spread(lines):
        out = patch_region(ex, 9, -5000, 70000, 1600, 1200, size=96, margin=16, preserve=0.0, lines=lines)
        lum = out.mean(-1)
        if both:                               # leave out the rows of the horizontal lines
            lum = lum[lum.mean(1) < 0.6]
        n = lum.shape[0] // 100
        blocks = np.median(lum[:n * 100].reshape(n, 100, -1), axis=1)     # (blocks down, columns)
        return blocks.min(0).max(), (blocks.max(0) - blocks.min(0)).max()  # a cut line: 1.0 in one block, 0.25 in another

    full, worst = spread(((151,), (91,) if both else ()))
    assert full > 0.9 and worst < 0.25, (full, worst)
    assert spread(((), ()))[1] > 0.5          # without keeping lines, they are cut at the cell borders


def test_evenly_spaced_lines_become_a_lattice():
    """Grout lines every 40 px repeat 8 times across the photo: copies keep their spacing (a lattice), instead of
    strips that keep each line whole but space them at random."""
    from texsynth.patches import layout_for, line_period
    assert line_period([10, 50, 90, 130, 170], 320) == pytest.approx(40.0)
    assert line_period([10, 50, 77, 160], 320) == 0.0
    assert line_period([10, 50], 320) == 0.0
    lat, lines = layout_for(_lined(vx=(20, 60, 100, 140, 180, 220, 260, 300), hy=(91,)))
    assert any(abs(v[0] - 40.0) < 1.0 and abs(v[1]) < 1e-6 for v in lat)
    assert lines[0] == () and lines[1]           # the lone horizontal line still gets strips
    lat, lines = layout_for(_lined(vx=(60, 200)))
    assert lat == () and lines[0]                # too few to repeat: kept whole, not a lattice


def test_chequerboard_copies_along_diagonals():
    """Light and dark tiles alternate: copies one tile apart would swap them, so the lattice is the diagonals."""
    from texsynth.patches import _chequer
    rng = np.random.default_rng(1)
    y, x = np.mgrid[:512, :512]
    tile = ((x // 64) + (y // 64)) % 2
    rgb = (0.3 + 0.4 * tile[..., None] + 0.05 * rng.random((512, 512, 3))).astype(np.float32)
    lat = _chequer(rgb, ((64.0, 0.0), (0.0, 64.0)))
    assert sorted(lat) == sorted(((64.0, 64.0), (64.0, -64.0)))
    plain = (0.5 + 0.05 * rng.random((512, 512, 3))).astype(np.float32)
    plain[(x % 64 < 2) | (y % 64 < 2)] = 0.2                  # grout lines, all tiles alike
    assert _chequer(plain, ((64.0, 0.0), (0.0, 64.0))) == ((64.0, 0.0), (0.0, 64.0))


TURNS = ((0, 0, 0), (1, 0, 0), (4, 0, 0), (6, 0, 0))


@pytest.mark.parametrize("lattice", [(), BOND])
@pytest.mark.parametrize("origin", [(0, 0), (1_000_007, -333), (2**40 + 3, -(2**39) + 11)])
def test_turned_copies_and_wandering_borders_keep_seams_and_determinism(lattice, origin):
    ex = _exemplar()
    x0, y0 = origin
    kw = dict(lattice=lattice, size=64, margin=12, turns=TURNS, warp=0.0 if lattice else 7.0)
    big = patch_region(ex, 7, x0, y0, 200, 180, **kw)
    part = patch_region(ex, 7, x0 + 37, y0 + 51, 90, 77, **kw)
    assert np.array_equal(big[51:51 + 77, 37:37 + 90], part)
    assert np.array_equal(big, patch_region(ex, 7, x0, y0, 200, 180, **kw))
    parts = patch_region(ex, 7, x0 + 37, y0 + 51, 90, 77, parts=True, **kw)
    assert np.array_equal(patch_region(ex, 7, x0, y0, 200, 180, parts=True, **kw)[2][:, 51:51 + 77, 37:37 + 90],
                          parts[2])


def test_wandering_borders_are_not_straight():
    """With warp the seam map's ridges are no longer straight rows and columns."""
    ex = _exemplar()
    straight = patch_region(ex, 3, 0, 0, 256, 256, size=64, margin=12, seam=True)[1]
    wander = patch_region(ex, 3, 0, 0, 256, 256, size=64, margin=12, seam=True, warp=8.0)[1]
    rows = lambda s: (s >= 0.49).mean(1).max()      # a row along the middle of a cross-fade, all the way across
    assert rows(straight) > 0.99 and rows(wander) < 0.6


def _tiles(x, y, p=32, gw=3):
    """Square tiles, each symmetric under every turn and mirror about its centre, light and dark in a chequer."""
    u, v = (x % p) - (p - 1) / 2, (y % p) - (p - 1) / 2
    shade = np.where(((x // p) + (y // p)) % 2 == 0, 0.7, 0.35)
    r = np.maximum(np.abs(u), np.abs(v))
    img = np.where(r > p / 2 - gw, 0.95, shade - 0.15 * np.cos(r / 3.0) ** 2)
    return np.repeat(img[..., None], 3, axis=2).astype(np.float32)


@pytest.mark.parametrize("origin", [(5, 9), (1_000_003, 77), (2**40 + 3, -(2**39) + 11)])
@pytest.mark.parametrize("err", [0.0, 0.2])
def test_turned_tiles_stay_in_step(origin, err):
    """symmetries_for finds the turns of a symmetric tiling and where they line up; copies turned that way still
    continue the tiling exactly."""
    from texsynth.patches import symmetries_for
    y, x = np.mgrid[0:320, 0:320]
    ex = _tiles(x + 11, y + 5)                     # the tile centres are not at the photo's centre
    lat = ((32.0, 32.0), (32.0, -32.0))
    turns = symmetries_for(ex, None, lat)
    assert len(turns) == 8
    x0, y0 = origin
    lat = ((32.0 - err, 32.0 + err), (32.0 + err, -32.0 + err))     # a lattice measured a little off, as in photos
    out = patch_region(ex, 5, x0, y0, 160, 160, lattice=lat, size=80, margin=12, preserve=0.0, turns=turns)
    ident = patch_region(ex, 5, x0, y0, 160, 160, lattice=lat, size=80, margin=12, preserve=0.0)
    if err == 0:
        yy, xx = np.mgrid[0:160, 0:160]
        assert np.allclose(out, _tiles(xx + x0 + 11, yy + y0 + 5), atol=1e-5)
    # the turned copies keep the tiling where the unturned ones put it: the grout (bright) lies in the same places
    assert ((out[..., 0] > 0.9) == (ident[..., 0] > 0.9)).mean() > 0.97


def test_grain_and_baked_light_limit_the_turns():
    from texsynth.patches import symmetries_for
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:256, 0:256]
    stripes = 0.5 + 0.3 * np.sin(y / 3.0 + rng.random((256, 256)) * 0.5)          # horizontal grain
    t = [s[0] for s in symmetries_for(np.repeat(stripes[..., None], 3, 2), None, ())]
    assert set(t) == {0, 2, 4, 6}                    # mirrors and the half turn keep the grain horizontal
    noise = rng.random((256, 256))
    t = [s[0] for s in symmetries_for(np.repeat(noise[..., None], 3, 2), None, ())]
    assert len(t) == 8


@pytest.mark.parametrize("origin", [(5, 9), (1_000_003, 77), (2**40 + 3, -(2**39) + 11)])
def test_cells_meet_on_the_joints_of_a_tile_grid(origin):
    """joints_for finds the grout of a grid of tiles; cells are then whole tiles that start on joints, so the
    texture keeps the tiling (the chequer included) at any distance, with seams and determinism."""
    from texsynth.patches import joints_for, symmetries_for
    y, x = np.mgrid[0:448, 0:448]
    ex = _tiles(x + 21, y + 9, p=64)
    lat = ((64.3, 63.7), (63.7, -64.3))                 # measured a little off
    j = joints_for(ex, lat, target=128)
    assert j is not None and (j["kx"], j["ky"]) == (2, 2) and j["lam"] == ((1, 1), (1, -1))
    x0, y0 = origin
    kw = dict(lattice=lat, size=128, margin=12, preserve=0.0, joints=j, turns=symmetries_for(ex, None, lat))
    big = patch_region(ex, 5, x0, y0, 300, 280, **kw)
    part = patch_region(ex, 5, x0 + 37, y0 + 51, 190, 177, **kw)
    assert np.array_equal(big[51:51 + 177, 37:37 + 190], part)
    assert np.array_equal(big, patch_region(ex, 5, x0, y0, 300, 280, **kw))
    # every cell border lies in the grout: the grout runs straight across the whole region, every 64 px or so
    g = big[..., 0] > 0.9
    full = np.flatnonzero(g.mean(0) > 0.97)
    assert len(full) >= 300 // 64 and np.all(np.diff(full)[np.diff(full) > 3] >= 64 - 2 * 6 - 2)
    full = np.flatnonzero(g.mean(1) > 0.97)
    assert len(full) >= 280 // 64 and np.all(np.diff(full)[np.diff(full) > 3] >= 64 - 2 * 6 - 2)
    tile = big[..., 0][~g]
    assert ((tile > 0.5).mean() > 0.3) and ((tile < 0.5).mean() > 0.3)


def _courses(x, y, bw=64, bh=26.6, joint=3):
    """A running bond whose courses are not a whole number of px tall (as in photos)."""
    row = np.floor(y / bh)
    xs = x + (row % 2) * (bw // 2)
    k = np.floor_divide(xs, bw)
    img = 0.3 + 0.35 * np.mod(np.sin(k * 12.9898 + row * 78.233) * 43758.5453, 1.0)    # each brick its own shade
    img = img + 0.06 * (np.mod(np.sin(x * 12.9898 + y * 78.233) * 43758.5453, 1.0) - 0.5)  # and grain
    img = np.where((y - row * bh < joint) | (xs % bw < joint), 0.92, img)
    return np.repeat(img[..., None], 3, axis=2).astype(np.float32)


@pytest.mark.parametrize("origin", [(5, 9), (1_000_003, 77), (2**40 + 3, -(2**39) + 11)])
def test_cell_rows_meet_on_the_courses(origin):
    """joints_for sees a running bond as courses (the vertical joints do not line up): cell rows then start on the
    photo's course joints, so the mortar between courses runs unbroken across the cells at any distance."""
    from texsynth.patches import joints_for
    y, x = np.mgrid[0:512, 0:512]
    ex = _courses(x + 7, y + 4)
    lat = ((64.0, 0.0), (32.0, 26.6))
    j = joints_for(ex, lat, target=96)
    assert j is not None and j["mode"] == "rows"
    x0, y0 = origin
    kw = dict(lattice=lat, size=96, margin=16, preserve=0.0, joints=j)
    big = patch_region(ex, 5, x0, y0, 300, 280, **kw)
    part = patch_region(ex, 5, x0 + 37, y0 + 51, 190, 177, **kw)
    assert np.array_equal(big[51:51 + 177, 37:37 + 190], part)
    assert np.array_equal(big, patch_region(ex, 5, x0, y0, 300, 280, **kw))
    rows = np.flatnonzero((big[..., 0] > 0.9).mean(1) > 0.95)          # mortar all the way across
    starts = rows[np.r_[True, np.diff(rows) > 1]]
    assert len(starts) >= 280 // 27 - 1
    assert np.all(np.abs(np.diff(starts) - 26.6) <= 2.5)


@pytest.mark.parametrize("origin", [(5, 9), (1_000_003, 77)])
def test_a_regular_bond_is_cut_along_its_joints(origin):
    """In a regular running bond the cells' borders follow each course's vertical joints (a staircase), so no
    brick is cut: every run of brick between two mortar columns is a whole brick long."""
    from texsynth.patches import joints_for
    y, x = np.mgrid[0:512, 0:512]
    ex = _courses(x + 7, y + 4)
    lat = ((64.0, 0.0), (32.0, 26.6))
    j = joints_for(ex, lat, target=96)
    assert j is not None and "K" in j
    x0, y0 = origin
    out = patch_region(ex, 5, x0, y0, 400, 260, lattice=lat, size=96, margin=16, preserve=0.0, joints=j)
    mortar = out[..., 0] > 0.9
    gaps = []
    for r in np.flatnonzero(mortar.mean(1) < 0.2)[::3]:              # rows through bricks
        cols = np.flatnonzero(mortar[r])
        starts = cols[np.r_[True, np.diff(cols) > 1]]
        starts = starts[starts > 0]                                   # not a joint cut off by the region's edge
        gaps += list(np.diff(starts))                                 # from one vertical joint to the next
    gaps = np.array(gaps)
    assert len(gaps) > 50 and np.all(np.abs(gaps - 64) <= 3)
    # and no brick is two bricks: away from its joints (the cross-fade) each brick is one shade
    for r in np.flatnonzero(mortar.mean(1) < 0.2)[::3]:
        cols = np.flatnonzero(mortar[r])
        starts = cols[np.r_[True, np.diff(cols) > 1]]
        starts = starts[starts > 0]
        for a, b in zip(starts[:-1], starts[1:]):
            inner = out[r, a + 14:b - 11, 0]
            assert abs(inner[:8].mean() - inner[-8:].mean()) < 0.03


@pytest.mark.parametrize("lattice,lines", [(((64.0, 0.0), (32.0, 26.6)), ((), ())), (((64.0, 0.0),), ((), ())),
                                           ((), ((), (24, 51, 77))), ((), ((40, 104), ()))])
@pytest.mark.parametrize("origin", [(3, 7), (1_000_003, -999_983), (2 ** 40 + 5, 2 ** 40 - 9)])
def test_quilted_copies_keep_seams_and_determinism(lattice, lines, origin):
    """Copies that meet on min-cost seams: overlapping regions made apart agree exactly, at any distance."""
    y, x = np.mgrid[0:400, 0:400]
    ex = np.concatenate([_courses(x + 7, y + 4), (0.5 + 0.3 * np.sin(x * 0.1) * np.cos(y * 0.07))[..., None]], -1)
    ex = ex.astype(np.float32)
    kw = dict(lattice=lattice, lines=lines, size=96, margin=16, preserve=0.0, quilt=True)
    x0, y0 = origin
    a = patch_region(ex, 11, x0, y0, 230, 190, **kw)
    b = patch_region(ex, 11, x0 + 77, y0 + 51, 230, 190, **kw)
    assert np.array_equal(a[51:, 77:], b[:-51, :-77])
    assert np.array_equal(a, patch_region(ex, 11, x0, y0, 230, 190, **kw))
    c = patch_region(ex, 11, x0 + 1, y0 + 1, 1, 1, **kw)            # a single pixel agrees too
    assert np.array_equal(c[0, 0], a[1, 1])


def test_quilted_seams_follow_the_copies():
    """A min-cost seam is not a straight line: where the copies meet varies along it."""
    y, x = np.mgrid[0:400, 0:400]
    ex = np.repeat(_courses(x + 7, y + 4)[..., :1], 4, -1).astype(np.float32)
    _, seam = patch_region(ex, 3, 0, 0, 300, 300, lattice=((64.0, 0.0),), size=96, margin=16, preserve=0.0,
                           quilt=True, seam=True)
    cols = [int(np.argmax(seam[r, 80:200])) for r in range(10, 90, 4)]   # the first vertical seam, row by row
    assert len(set(cols)) > 2


@pytest.mark.parametrize("origin", [(3, 7), (2 ** 40 + 5, -(2 ** 40) + 9)])
def test_quilted_copies_in_step_with_a_second_vector(origin):
    """A second lattice vector (`second_vector`) keeps every quilted copy in step: overlapping regions still agree,
    and the bond's vertical joints stay a brick apart."""
    from texsynth.patches import second_vector
    y, x = np.mgrid[0:400, 0:400]
    ex = _courses(x + 7, y + 4).astype(np.float32)
    v2 = second_vector(ex, (64.0, 0.0))
    k = abs(v2[1]) / 26.6
    assert v2 is not None and abs(k - round(k)) * 26.6 < 2 and round(k) >= 1     # a whole number of courses
    kw = dict(lattice=((64.0, 0.0),), size=96, margin=16, preserve=0.0, quilt=True, quilt_lattice=((64.0, 0.0), v2))
    x0, y0 = origin
    a = patch_region(ex, 2, x0, y0, 230, 190, **kw)
    b = patch_region(ex, 2, x0 + 61, y0 + 47, 230, 190, **kw)
    assert np.array_equal(a[47:, 61:], b[:-47, :-61])
    mortar = a[..., 0] > 0.9
    gaps = []
    for r in np.flatnonzero(mortar.mean(1) < 0.2)[::3]:
        cols = np.flatnonzero(mortar[r])
        starts = cols[np.r_[True, np.diff(cols) > 1]]
        gaps += list(np.diff(starts[starts > 0]))
    gaps = np.array(gaps)
    assert len(gaps) > 20 and np.mean(np.abs(gaps - 64) <= 3) > 0.95
