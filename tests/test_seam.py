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
