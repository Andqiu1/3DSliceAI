"""Core guarantees from roadmap.md: seamless, deterministic, random access, local."""
import numpy as np
import pytest
import torch

from texsynth.model import GenConfig, Generator
from texsynth.noise import build_input
from texsynth.region import generate_region, generate_region_float

torch.manual_seed(0)
CFG = GenConfig()
MODEL = Generator(CFG).eval()        # random weights: guarantees must hold for ANY weights
TOL = 1e-5


def f(x0, y0, w, h, seed=11):
    return generate_region_float(MODEL, seed, x0, y0, w, h)


@pytest.mark.parametrize("origin", [0, 10**6, -777_777, 2**40 + 3])
def test_seam_overlapping_regions_match(origin):
    # Two regions generated independently, at arbitrary (unaligned) origins, overlap.
    a = f(origin + 3, origin - 5, 211, 157)
    b = f(origin + 90, origin + 41, 233, 190)
    ov_x0, ov_y0, ov_x1, ov_y1 = origin + 90, origin + 41, origin + 3 + 211, origin - 5 + 157
    pa = a[:, ov_y0 - (origin - 5):ov_y1 - (origin - 5), ov_x0 - (origin + 3):ov_x1 - (origin + 3)]
    pb = b[:, :ov_y1 - ov_y0, :ov_x1 - ov_x0]
    assert pa.shape == pb.shape and pa.numel() > 0
    assert (pa - pb).abs().max().item() < TOL


def test_tiled_equals_single_shot():
    one = generate_region(MODEL, 5, -100, 40, 300, 260, tile=10_000)
    tiled = generate_region(MODEL, 5, -100, 40, 300, 260, tile=64)
    assert (one.astype(int) - tiled.astype(int)).__abs__().max() <= 1     # at most 1 LSB from float noise
    assert (one != tiled).mean() < 1e-3


def test_deterministic():
    a = generate_region(MODEL, 9, 123, 456, 200, 200)
    assert np.array_equal(a, generate_region(MODEL, 9, 123, 456, 200, 200))
    assert not np.array_equal(a, generate_region(MODEL, 10, 123, 456, 200, 200))


def test_random_access_cost_is_position_independent():
    # The noise window needed for a region (region + fixed halo) has the same size wherever
    # the region sits, so cost at 10^6 equals cost at 0.
    n = lambda o: (lambda r: r[1] - r[0])(MODEL.in_range(o, o + 256))
    assert len({n(o) for o in (0, 4, 10**6, 10**6 + 4, 2**50, -2**50)}) == 1
    a = generate_region(MODEL, 2, 10**6, 10**6, 128, 128)
    assert a.shape == (128, 128, 3) and a.std() > 0


def test_output_depends_only_on_bounded_neighbourhood():
    # Perturb noise just outside the exact halo: the region must not change at all.
    x0, y0, w, h, seed = 40, 60, 100, 90, 3
    ax0, ax1 = MODEL.in_range(x0, x0 + w)
    ay0, ay1 = MODEL.in_range(y0, y0 + h)
    z = build_input(CFG.noise_ch, CFG.coarse, seed, ax0 - 10, ay0 - 10, ax1 - ax0 + 20, ay1 - ay0 + 20)
    inner = z[:, 10:-10, 10:-10].clone()
    z2 = z.clone(); z2[:, :10] += 5; z2[:, -10:] += 5; z2[:, :, :10] -= 5; z2[:, :, -10:] -= 5
    with torch.no_grad():
        o1 = MODEL(z[:, 10:-10, 10:-10][None])
        o2 = MODEL(z2[:, 10:-10, 10:-10][None])
    assert torch.equal(o1, o2)
    # and perturbing a cell *inside* the halo does change something
    z3 = inner.clone(); z3[:, 0, 0] += 5
    with torch.no_grad():
        assert not torch.equal(MODEL(z3[None]), o1)


def test_no_normalisation_or_global_ops():
    bad = (torch.nn.BatchNorm2d, torch.nn.InstanceNorm2d, torch.nn.GroupNorm, torch.nn.LayerNorm,
           torch.nn.AdaptiveAvgPool2d, torch.nn.MultiheadAttention)
    assert not any(isinstance(m, bad) for m in MODEL.modules())


# --- texture conditioning (shared model) -------------------------------------------------
COND = Generator(GenConfig(n_textures=3)).eval()
with torch.no_grad():                         # make the codes matter strongly for the test
    for _f in COND.film:
        _f.weight.mul_(25)


def test_codes_change_the_texture():
    a = generate_region_float(COND, 4, 0, 0, 96, 96, code=COND.texture_code(0).detach())
    b = generate_region_float(COND, 4, 0, 0, 96, 96, code=COND.texture_code(1).detach())
    assert (a - b).abs().mean().item() > 1e-3


def test_seam_holds_with_a_texture_code():
    code = COND.texture_code(2).detach()
    a = generate_region_float(COND, 6, 10**6 + 1, -10**6, 180, 150, code=code)
    b = generate_region_float(COND, 6, 10**6 + 70, -10**6 + 33, 200, 160, code=code)
    pa, pb = a[:, 33:150, 69:180], b[:, :117, :111]
    assert pa.numel() > 0 and (pa - pb).abs().max().item() < TOL


def test_code_is_spatially_constant_so_locality_is_unchanged():
    code = COND.texture_code(1).detach()[None]
    x0, y0, w, h = 20, 30, 80, 70
    ax0, ax1 = COND.in_range(x0, x0 + w)
    ay0, ay1 = COND.in_range(y0, y0 + h)
    z = build_input(COND.cfg.noise_ch, COND.cfg.coarse, 1, ax0 - 8, ay0 - 8, ax1 - ax0 + 16, ay1 - ay0 + 16)
    z2 = z.clone(); z2[:, :8] += 4; z2[:, -8:] += 4; z2[:, :, :8] -= 4; z2[:, :, -8:] -= 4
    with torch.no_grad():
        o1 = COND(z[:, 8:-8, 8:-8][None], code)
        o2 = COND(z2[:, 8:-8, 8:-8][None], code)
    assert torch.equal(o1, o2)


def test_three_coarse_levels_keep_the_seam_guarantee_at_huge_offsets():
    """Adding a 256 px noise level must not break exact agreement of overlapping regions."""
    m = Generator(GenConfig(coarse=((4, 8), (16, 8), (64, 8)))).eval()
    for o in (0, 10**6 + 7, 2**40 + 3, -2**38 + 5):
        a = generate_region_float(m, 5, o + 3, o - 5, 211, 157)
        b = generate_region_float(m, 5, o + 90, o + 41, 233, 190)
        ov_x0, ov_y0, ov_x1, ov_y1 = o + 90, o + 41, o + 3 + 211, o - 5 + 157
        pa = a[:, ov_y0 - (o - 5):ov_y1 - (o - 5), ov_x0 - (o + 3):ov_x1 - (o + 3)]
        pb = b[:, :ov_y1 - ov_y0, :ov_x1 - ov_x0]
        assert pa.shape == pb.shape and pa.numel() > 0
        assert (pa - pb).abs().max().item() < TOL


def test_init_from_old_model_with_an_extra_coarse_level_starts_identical(tmp_path):
    """Fine-tuning adds a noise level; with its input weights at zero the new model equals the old one."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from train import init_from
    from texsynth import checkpoint
    old = Generator(GenConfig(n_textures=2)).eval()
    checkpoint.save(tmp_path / "old.pt", old, ["a", "b"], seed=3)
    new = Generator(GenConfig(n_textures=2, coarse=((4, 8), (16, 8), (64, 8))))
    init_from(new, str(tmp_path / "old.pt"), ["a", "b"])
    new.eval()
    z_old = build_input(old.cfg.noise_ch, old.cfg.coarse, 3, 0, 0, 40, 40)[None]
    z_new = build_input(new.cfg.noise_ch, new.cfg.coarse, 3, 0, 0, 40, 40)[None]
    code = old.texture_code([1])
    assert torch.allclose(old(z_old, code), new(z_new, new.texture_code([1])), atol=1e-6)


def test_lattice_channels_keep_the_seam_guarantee_at_huge_offsets():
    """The brick / plank / tile channels are integer functions of absolute coordinates: overlapping regions
    generated independently must still agree exactly, at 2**50 px as at 0, with a texture code driving the gate."""
    m = Generator(GenConfig(n_textures=1, embed_dim=16, widths=(24, 16, 12), coarse=((4, 4), (16, 4)), lattice=True)).eval()
    code = torch.randn(16)
    for o in (0, 10**6 + 7, 2**50 + 3, -2**48 + 5):
        a = generate_region_float(m, 5, o + 3, o - 5, 211, 157, code=code)
        b = generate_region_float(m, 5, o + 90, o + 41, 233, 190, code=code)
        ov_x0, ov_y0, ov_x1, ov_y1 = o + 90, o + 41, o + 3 + 211, o - 5 + 157
        pa = a[:, ov_y0 - (o - 5):ov_y1 - (o - 5), ov_x0 - (o + 3):ov_x1 - (o + 3)]
        pb = b[:, :ov_y1 - ov_y0, :ov_x1 - ov_x0]
        assert pa.shape == pb.shape and pa.numel() > 0
        assert (pa - pb).abs().max().item() < TOL


LAYOUT_CFG = dict(n_textures=1, embed_dim=16, widths=(24, 16, 12), coarse=((4, 4), (16, 4)), layout_ch=6, layout_noise=4,
                  layout_width=12, layout_dil=(1, 2, 4, 2, 1))


def test_layout_upsampling_is_bilinear_between_cell_centres():
    from texsynth.model import _up4
    x = torch.tensor([0.0, 8.0, 0.0, 16.0])[None, None, None, :].expand(1, 1, 1, 4)
    y = _up4(x, 3)[0, 0, 0]
    assert y.shape[0] == 12
    assert torch.allclose(y[:4], torch.tensor([1.0, 3.0, 5.0, 7.0]))           # between cells 0 and 1
    assert torch.allclose(y[4:8], torch.tensor([7.0, 5.0, 3.0, 1.0]))          # between cells 1 and 2


def test_layout_range_covers_the_window_for_any_alignment():
    m = Generator(GenConfig(**LAYOUT_CFG))
    M = m.cfg.layout_margin
    for a in range(-17, 9):
        for w in (1, 5, 36, 37):
            lo, hi, s = m.layout_range(a, a + w)
            u0 = 4 * (lo + M) + 2                                              # first stage-0 cell the layout supplies
            n_up = 4 * (hi - lo - 2 * M - 1)
            assert s >= 0 and u0 + s == a and s + w <= n_up


def test_layout_network_keeps_the_seam_guarantee_at_huge_offsets():
    """With a 700 px reach layout network in front of the renderer, independently generated overlapping regions
    must still agree exactly, with and without the lattice channels, at 2**50 px as at 0."""
    for lattice in (False, True):
        m = Generator(GenConfig(lattice=lattice, **LAYOUT_CFG)).eval()
        code = torch.randn(16)
        for o in (0, 10**6 + 7, 2**50 + 3, -2**48 + 5):
            a = generate_region_float(m, 5, o + 3, o - 5, 211, 157, code=code)
            b = generate_region_float(m, 5, o + 90, o + 41, 233, 190, code=code)
            ov_x0, ov_y0, ov_x1, ov_y1 = o + 90, o + 41, o + 3 + 211, o - 5 + 157
            pa = a[:, ov_y0 - (o - 5):ov_y1 - (o - 5), ov_x0 - (o + 3):ov_x1 - (o + 3)]
            pb = b[:, :ov_y1 - ov_y0, :ov_x1 - ov_x0]
            assert pa.shape == pb.shape and pa.numel() > 0
            assert (pa - pb).abs().max().item() < TOL


def test_layout_noise_outside_the_computed_window_does_not_matter():
    """`layout_range` is exactly what a window needs: giving the layout network three more cells of noise on every
    side, and randomising those extra cells, changes no output pixel."""
    from texsynth.noise import build_input, layout_noise
    m = Generator(GenConfig(**LAYOUT_CFG)).eval()
    x0, y0, w, h = 200, 301, 21, 20
    ax0, ax1 = m.in_range(x0, x0 + w); ay0, ay1 = m.in_range(y0, y0 + h)
    z = build_input(m.cfg.noise_ch, m.cfg.coarse, 1, ax0, ay0, ax1 - ax0, ay1 - ay0)[None]
    lx0, lx1, sx = m.layout_range(ax0, ax1); ly0, ly1, sy = m.layout_range(ay0, ay1)
    exact = layout_noise(1, lx0, ly0, lx1 - lx0, ly1 - ly0, m.cfg.layout_noise)[None]
    big = layout_noise(1, lx0 - 3, ly0 - 3, lx1 - lx0 + 6, ly1 - ly0 + 6, m.cfg.layout_noise)[None].clone()
    assert torch.equal(big[..., 3:-3, 3:-3], exact)
    ring = torch.ones_like(big, dtype=torch.bool); ring[..., 3:-3, 3:-3] = False
    big[ring] = big[ring] * -3.0 + 2.0                                          # change only the extra cells
    with torch.no_grad():
        o1 = m(z, None, zl=exact, lay=(sx, sy))
        o2 = m(z, None, zl=big, lay=(sx + 12, sy + 12))
    assert (o1 - o2).abs().max().item() < 1e-5


def test_parametric_lattice_keeps_the_seam_guarantee_at_huge_offsets():
    """Overlapping regions generated independently agree exactly with the parametric lattice in the input, for
    running bond, tiles, a vertical wall and one-axis structure, at 2**50 px as at 0."""
    m = Generator(GenConfig(n_textures=1, embed_dim=16, widths=(24, 16, 12), coarse=((4, 4), (16, 4)), plattice=True)).eval()
    assert m.cfg.in_ch == 16 + 8 + 10
    code = torch.randn(16)
    for params in ((96, 48, 0.5, 0, 1, 1), (192, 192, 0.0, 0, 1, 0.5), (40, 120, 1 / 3, 1, 1, 1), (0, 60, 0.0, 0, 0, 1)):
        for o in (0, 10**6 + 7, 2**50 + 3, -2**48 + 5):
            a = generate_region_float(m, 5, o + 3, o - 5, 211, 157, code=code, lattice_params=params)
            b = generate_region_float(m, 5, o + 90, o + 41, 233, 190, code=code, lattice_params=params)
            ov_x0, ov_y0, ov_x1, ov_y1 = o + 90, o + 41, o + 3 + 211, o - 5 + 157
            pa = a[:, ov_y0 - (o - 5):ov_y1 - (o - 5), ov_x0 - (o + 3):ov_x1 - (o + 3)]
            pb = b[:, :ov_y1 - ov_y0, :ov_x1 - ov_x0]
            assert pa.shape == pb.shape and pa.numel() > 0
            assert (pa - pb).abs().max().item() < TOL, (params, o)


def test_parametric_lattice_changes_the_output_and_is_required():
    m = Generator(GenConfig(n_textures=1, embed_dim=16, widths=(24, 16, 12), coarse=((4, 4),), plattice=True)).eval()
    a = generate_region_float(m, 5, 0, 0, 64, 64, lattice_params=(96, 48, 0.5, 0, 1, 1))
    b = generate_region_float(m, 5, 0, 0, 64, 64, lattice_params=(0, 0, 0, 0, 0, 0))
    assert (a - b).abs().max() > 1e-4
    with pytest.raises(ValueError):
        generate_region_float(m, 5, 0, 0, 64, 64)


def _stage_model():
    return Generator(GenConfig(n_textures=1, embed_dim=16, widths=(24, 16, 12), coarse=((4, 4),), plattice=True,
                               plattice_stages=True)).eval()


def test_stage_windows_match_the_activations_for_any_alignment():
    """The per-stage lattice windows have exactly the size of the activation they are appended to."""
    m = _stage_model()
    code = torch.randn(16)
    for x0, y0, w, h in ((0, 0, 64, 64), (3, -5, 77, 41), (2**49 + 1, -2**47 + 3, 50, 90)):
        generate_region_float(m, 5, x0, y0, w, h, code=code, lattice_params=(96, 48, 0.5, 0, 1, 1))   # asserts shapes


def test_stage_lattice_keeps_the_seam_guarantee_at_huge_offsets():
    """With the lattice also fed at 2 px and 1 px resolution, overlapping regions generated independently still
    agree exactly, for running bond, tiles, a vertical wall and one-axis structure, at 2**50 px as at 0."""
    m = _stage_model()
    assert len(m.inject) == 2
    code = torch.randn(16)
    for params in ((96, 48, 0.5, 0, 1, 1), (192, 192, 0.0, 0, 1, 0.5), (40, 120, 1 / 3, 1, 1, 1), (0, 60, 0.0, 0, 0, 1)):
        for o in (0, 10**6 + 7, 2**50 + 3, -2**48 + 5):
            a = generate_region_float(m, 5, o + 3, o - 5, 211, 157, code=code, lattice_params=params)
            b = generate_region_float(m, 5, o + 90, o + 41, 233, 190, code=code, lattice_params=params)
            ov_x0, ov_y0, ov_x1, ov_y1 = o + 90, o + 41, o + 3 + 211, o - 5 + 157
            pa = a[:, ov_y0 - (o - 5):ov_y1 - (o - 5), ov_x0 - (o + 3):ov_x1 - (o + 3)]
            pb = b[:, :ov_y1 - ov_y0, :ov_x1 - ov_x0]
            assert pa.shape == pb.shape and pa.numel() > 0
            assert (pa - pb).abs().max().item() < TOL, (params, o)


def test_stage_lattice_is_used_and_required():
    """The per-stage channels change the output (with the stage-0 lattice fixed), and the model refuses to run
    without them."""
    m = _stage_model()
    from texsynth.region import stage_lattice_inputs
    params = (96, 48, 0.5, 0, 1, 1)
    ax0, ax1 = m.in_range(0, 64)
    z = build_input(m.cfg.noise_ch, m.cfg.coarse, 5, ax0, ax0, ax1 - ax0, ax1 - ax0, plattice=params)[None]
    st = [p[None] for p in stage_lattice_inputs(m, 5, ax0, ax0, ax1, ax1, params)]
    other = [p[None] for p in stage_lattice_inputs(m, 5, ax0, ax0, ax1, ax1, (60, 30, 0.0, 0, 1, 1))]
    with torch.no_grad():
        a, b = m(z, None, stages=st), m(z, None, stages=other)
    assert (a - b).abs().max() > 1e-4
    with pytest.raises(ValueError):
        m(z, None)


def test_stage_noise_keeps_the_seam_guarantee_and_changes_the_output():
    """Fine white noise at 2 px and 1 px resolution (with or without the per-stage lattice): overlapping regions
    still agree exactly at huge offsets, the noise reaches the output, and the model refuses to run without it."""
    for cfg in (GenConfig(n_textures=1, embed_dim=16, widths=(24, 16, 12), coarse=((4, 4),), noise_stages=4),
                GenConfig(n_textures=1, embed_dim=16, widths=(24, 16, 12), coarse=((4, 4),), plattice=True,
                          plattice_stages=True, noise_stages=4)):
        m = Generator(cfg).eval()
        assert len(m.inject) == 2
        params = (96, 48, 0.5, 0, 1, 1) if cfg.plattice else None
        code = torch.randn(16)
        for o in (0, 2**50 + 3, -2**48 + 5):
            a = generate_region_float(m, 5, o + 3, o - 5, 150, 120, code=code, lattice_params=params)
            b = generate_region_float(m, 5, o + 60, o + 31, 160, 130, code=code, lattice_params=params)
            pa, pb = a[:, 36:115, 57:150], b[:, :79, :93]
            assert pa.shape == pb.shape and (pa - pb).abs().max().item() < TOL, o
        from texsynth.region import stage_inputs
        ax0, ax1 = m.in_range(0, 64)
        z = build_input(m.cfg.noise_ch, m.cfg.coarse, 5, ax0, ax0, ax1 - ax0, ax1 - ax0, plattice=params)[None]
        st = [p[None] for p in stage_inputs(m, 5, ax0, ax0, ax1, ax1, params)]
        other = [p.clone() for p in st]
        other[-1][:, -cfg.noise_stages:] = torch.randn_like(other[-1][:, -cfg.noise_stages:])   # only the 1 px noise
        with torch.no_grad():
            assert (m(z, None, stages=st) - m(z, None, stages=other)).abs().max() > 1e-4
        with pytest.raises(ValueError):
            m(z, None)
