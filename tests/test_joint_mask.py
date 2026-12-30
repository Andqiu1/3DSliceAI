"""The joint mask (GenConfig.joint_mask): pieces and joints drawn as two layers and put together by the lattice's
joint distance.  The seam, determinism and far-offset guarantees must hold for any weights, and a model grown
from one without the mask must start out computing exactly what that one did."""
import numpy as np
import pytest
import torch

from texsynth.model import Generator, GenConfig, composite
from texsynth.noise import JOINT_CAP, joint_distance
from texsynth.region import generate_region, generate_region_float
from texsynth.tiling import pinwheel

TOL = 1e-5
LATTICES = [
    (96, 48, 0.5, 0, 1, 1),                    # running bond
    (192, 192, 0.0, 0, 1, 0.5),                # tiles, one weak axis
    (40, 120, 1 / 3, 1, 1, 1),                 # a vertical wall
    (0, 60, 0.0, 0, 0, 1),                     # rows only
    (250, 68, 0.0, 0, 1, 1, 13),               # herringbone turned 45 degrees and mirrored
    (86, 86, 0, 0, 1, 1, 0, 24),               # octagons and corner squares
    pinwheel(51.25),                           # a general tiling
]


def _model(joint_mask=True, seed=0):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        m = Generator(GenConfig(n_textures=1, embed_dim=16, widths=(24, 16, 12), coarse=((4, 4), (16, 4)), out_ch=4,
                                plattice=True, plattice_stages=True, noise_stages=2, joint_mask=joint_mask)).eval()
        if joint_mask:                         # make the two layers differ, as after training
            with torch.no_grad():
                m.out.weight[4:8] = torch.randn_like(m.out.weight[4:8]) * 0.5
                m.out.bias[8] = 0.3
    return m


@pytest.mark.parametrize("params", LATTICES)
def test_joint_distance_is_exact_across_windows_and_far_away(params):
    for o in (0, 10**6 + 7, 2**40 + 3, -2**38 + 5):
        a = joint_distance(5, o + 3, o - 5, 211, 157, params)
        b = joint_distance(5, o + 90, o + 41, 233, 190, params)
        pa = a[46:, 87:]
        pb = b[:157 - 46, :211 - 87]
        assert pa.shape == pb.shape and pa.size > 0
        assert np.array_equal(pa, pb), (params, o)
        assert a.min() >= 0 and a.max() <= JOINT_CAP


@pytest.mark.parametrize("params", LATTICES)
def test_joint_distance_marks_joints(params):
    d = joint_distance(5, 1000, 2000, 512, 512, params)
    near = (d < 1.0).mean()
    assert 0.002 < near < 0.25, (params, near)          # thin joint lines, not everywhere and not nowhere


def test_no_lattice_means_no_joints():
    for p in (None, (0, 0, 0, 0, 0, 0), (37.0, 23.0, 0.5, 0, 0.0, 0.0)):
        assert (joint_distance(5, 0, 0, 64, 64, p) == JOINT_CAP).all()


def test_rows_only_lattice_has_no_column_joints():
    d = joint_distance(5, 0, 0, 300, 300, (0, 60, 0.0, 0, 0, 1))
    assert np.allclose(d, d[:, :1])                       # depends on y only
    assert (d.min(axis=0) < 1).all() and d.max() > 10


def test_distance_to_a_chevrons_seam_is_in_pixels():
    """Beside a seam the distance grows by one a pixel, although the planks that end there lie at 45 degrees."""
    from texsynth.noise import param_lattice_field
    p = (160, 40, 0.0, 0, 1.0, 1.0, 3)
    d = joint_distance(5, 0, 0, 600, 600, p)
    along = param_lattice_field(5, 0, 0, 600, 600, p, stride=1).numpy()[4] * JOINT_CAP        # measured along the planks
    across = param_lattice_field(5, 0, 0, 600, 600, p, stride=1).numpy()[5] * JOINT_CAP
    near = (along > 2) & (along < 8) & (across > along)                                      # the seam is the nearest joint
    step = np.abs(np.diff(d, axis=1))[near[:, 1:] & near[:, :-1]]
    assert near.sum() > 500 and abs(np.median(step) - 1) < 0.02
    assert d.max() == JOINT_CAP


@pytest.mark.parametrize("params", LATTICES)
def test_regions_with_the_joint_mask_agree_where_they_overlap(params):
    m = _model()
    code = torch.randn(16, generator=torch.Generator().manual_seed(3))
    for o in (0, 10**6 + 7, 2**40 + 3):
        a = generate_region_float(m, 5, o + 3, o - 5, 131, 97, code=code, lattice_params=params)
        b = generate_region_float(m, 5, o + 50, o + 21, 143, 120, code=code, lattice_params=params)
        pa = a[:, 26:, 47:]
        pb = b[:, :97 - 26, :131 - 47]
        assert pa.shape == pb.shape and pa.numel() > 0
        assert (pa - pb).abs().max().item() < TOL, (params, o)
        assert a.shape[0] == 4


def test_joint_mask_is_deterministic_and_tiles_like_one_shot():
    m = _model()
    code = torch.randn(16, generator=torch.Generator().manual_seed(4))
    p = LATTICES[0]
    a = generate_region(m, 9, 10**6, -3 * 10**6, 200, 150, code=code, lattice_params=p)
    b = generate_region(m, 9, 10**6, -3 * 10**6, 200, 150, code=code, lattice_params=p)
    c = generate_region(m, 9, 10**6, -3 * 10**6, 200, 150, tile=64, code=code, lattice_params=p)
    assert np.array_equal(a, b)
    assert np.abs(a.astype(int) - c.astype(int)).max() <= 1 and (a != c).mean() < 1e-3    # as test_seam: 1 LSB of float noise


def test_joints_are_drawn_from_the_joints_layer_with_sharp_edges():
    m = _model()
    code = torch.randn(16, generator=torch.Generator().manual_seed(5))
    p = LATTICES[0]
    out = generate_region_float(m, 5, 0, 0, 200, 200, code=code, lattice_params=p)
    d = torch.from_numpy(joint_distance(5, 0, 0, 200, 200, p))
    # on the joints the output differs from deep inside the pieces: the joints layer is in use
    assert (d >= JOINT_CAP).any() and (d < 0.5).any()
    assert (out[:, d < 0.5].mean(1) - out[:, d >= JOINT_CAP].mean(1)).abs().max() > 1e-3
    # mask is 0 or 1 except in a 1 px ramp: the composite equals one layer or the other almost everywhere
    lay = torch.rand(1, 9, 8, 8)
    dist = torch.linspace(0, 12, 64).reshape(1, 1, 8, 8)
    y = composite(lay, dist, 4)
    half = 7 * torch.sigmoid(lay[:, 8:9]) - 1
    m_ = (dist - half + 0.5).clamp(0, 1)
    assert torch.allclose(y, m_ * lay[:, :4] + (1 - m_) * lay[:, 4:8])
    assert ((m_ > 0) & (m_ < 1)).float().mean() < 0.2


def test_a_model_grown_from_one_without_the_mask_starts_out_the_same():
    old = _model(joint_mask=False, seed=1)
    new = _model(joint_mask=True, seed=2)
    st = {k: v.clone() for k, v in old.state_dict().items()}
    w0, b0 = st["out.weight"], st["out.bias"]
    st["out.weight"] = torch.cat([w0, w0, torch.zeros_like(w0[:1])], 0)
    st["out.bias"] = torch.cat([b0, b0, torch.full_like(b0[:1], float(np.log(3 / 4)))], 0)
    new.load_state_dict(st)
    code = torch.randn(16, generator=torch.Generator().manual_seed(6))
    for p in LATTICES[:3]:
        a = generate_region_float(old, 5, 10**6, 77, 120, 90, code=code, lattice_params=p)
        b = generate_region_float(new, 5, 10**6, 77, 120, 90, code=code, lattice_params=p)
        assert (a - b).abs().max().item() < 1e-6
