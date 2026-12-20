"""The 2D guarantees repeated in 3D: seamless, deterministic, random access, local (roadmap.md)."""
import numpy as np
import pytest
import torch

from texsynth.solid import (SolidConfig, SolidGenerator, noise_volume, solid_block, solid_face, solid_input,
                            solid_region_float)

torch.manual_seed(0)
# A small network keeps the tests quick.  The guarantees come from the architecture, so they hold for any weights.
CFG = SolidConfig(noise_ch=4, coarse=((4, 2), (16, 2)), widths=(8, 8, 8), dilations=((1, 2), (1,), (1,)))
MODEL = SolidGenerator(CFG).eval()
TOL = 1e-5


def region(x0, y0, z0, w, h, d, seed=11):
    return solid_region_float(MODEL, seed, x0, y0, z0, w, h, d)


# --- noise -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("origin", [0, 10**6, -777_777, 2**40 + 3])
def test_noise_box_is_a_crop_of_a_larger_box(origin):
    big = noise_volume(7, origin - 3, origin + 5, origin, 20, 18, 16, 3)
    small = noise_volume(7, origin + 2, origin + 9, origin + 6, 9, 7, 5, 3)
    assert torch.equal(big[:, 6:11, 4:11, 5:14], small)


def test_noise_differs_by_seed_level_channel_and_axis():
    a = noise_volume(1, 0, 0, 0, 12, 12, 12, 2)
    assert not torch.equal(a, noise_volume(2, 0, 0, 0, 12, 12, 12, 2))
    assert not torch.equal(a, noise_volume(1, 0, 0, 0, 12, 12, 12, 2, level=1))
    assert not torch.equal(a[0], a[1])
    for axes in ((0, 1), (0, 2), (1, 2)):            # no axis may mirror another
        assert not torch.equal(a[0], a[0].transpose(*axes))


def test_noise_has_zero_mean_and_unit_variance():
    a = noise_volume(3, -40, 17, 10**9, 48, 48, 48, 4)
    assert abs(a.mean().item()) < 0.01 and abs(a.var().item() - 1.0) < 0.01
    lag = [(a[:, 1:] * a[:, :-1]).mean().item(), (a[:, :, 1:] * a[:, :, :-1]).mean().item(),
           (a[..., 1:] * a[..., :-1]).mean().item()]
    assert max(abs(v) for v in lag) < 0.01           # neighbors along each axis are uncorrelated


def test_input_box_is_a_crop_of_a_larger_box():
    big = solid_input(CFG, 5, -37, 10, 99, 50, 44, 40)
    small = solid_input(CFG, 5, -20, 21, 113, 17, 19, 15)
    assert big.shape[0] == CFG.in_ch
    assert torch.equal(big[:, 14:29, 11:30, 17:34], small)


# --- geometry ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("smooth", [True, False])
@pytest.mark.parametrize("origin", [0, 10**6, -777_777, 2**40 + 3])
def test_coarse_lattices_crop_exactly_smooth_or_hard(smooth, origin):
    cfg = SolidConfig(noise_ch=2, coarse=((4, 2), (16, 2)), coarse_smooth=smooth)
    big = solid_input(cfg, 5, origin - 3, origin + 2, -origin, 40, 37, 35)
    small = solid_input(cfg, 5, origin + 6, origin + 9, -origin + 11, 17, 13, 9)
    assert torch.equal(big[:, 11:20, 7:20, 9:26], small)


def test_smooth_coarse_lattices_have_no_cell_edges_and_unit_variance():
    smooth = solid_input(SolidConfig(noise_ch=1, coarse=((16, 4),)), 3, 0, 0, 0, 96, 96, 96)[1:]
    hard = solid_input(SolidConfig(noise_ch=1, coarse=((16, 4),), coarse_smooth=False), 3, 0, 0, 0, 96, 96, 96)[1:]
    # The jump from one voxel to the next across a cell edge, against the jump inside a cell.
    edge = lambda v: (v[..., 16::16] - v[..., 15:-1:16]).abs().mean().item()
    inside = lambda v: (v[..., 8::16] - v[..., 7:-1:16]).abs().mean().item()
    assert edge(hard) > 0.5 and inside(hard) == 0.0              # hard cells: all of the change is at the edges
    assert edge(smooth) < 0.1                                    # smooth: no step at a cell edge
    assert smooth.mean().abs().item() < 0.1 and smooth.std().item() == pytest.approx(1.0, abs=0.12)


def test_checkpoints_from_before_the_option_keep_hard_cells():
    old = CFG.to_dict()
    del old["coarse_smooth"]
    assert SolidConfig.from_dict(old).coarse_smooth is False
    assert SolidConfig.from_dict(CFG.to_dict()).coarse_smooth is True


@pytest.mark.parametrize("a,b", [(0, 1), (1, 2), (3, 67), (-5, 9), (10**6 + 1, 10**6 + 50), (-2**40 - 3, -2**40)])
def test_ranges_cover_the_request(a, b):
    lo, hi = MODEL.out_range(*MODEL.in_range(a, b))
    assert lo <= a and b <= hi
    assert hi - lo < (b - a) + 2 * CFG.stride        # and waste less than a cell either side


def test_output_shape_matches_the_bookkeeping():
    z = solid_input(CFG, 1, 0, 0, 0, 14, 13, 12)
    out = MODEL(z[None])[0]
    expect = [(lambda r: r[1] - r[0])(MODEL.out_range(0, n)) for n in (14, 13, 12)]
    assert list(out.shape) == [CFG.out_ch, expect[2], expect[1], expect[0]]


# --- the guarantees ----------------------------------------------------------------------------------

@pytest.mark.parametrize("origin", [0, 10**6, -777_777, 2**40 + 3])
def test_seam_overlapping_boxes_match(origin):
    # Two boxes generated independently, at unaligned origins, overlap in a 20 x 17 x 13 box.
    a = region(origin + 3, origin - 5, origin + 1, 30, 26, 22)
    b = region(origin + 13, origin + 4, origin + 10, 27, 29, 24)
    pa = a[:, 9:22, 9:26, 10:30]
    pb = b[:, :13, :17, :20]
    assert pa.shape == pb.shape and pa.numel() > 0
    assert (pa - pb).abs().max().item() < TOL


def test_slab_equals_the_same_slice_of_a_box():
    box = region(-9, 14, 30, 24, 22, 20)
    for z in (0, 7, 19):                             # one voxel thick, any phase of the stride
        slab = region(-9, 14, 30 + z, 24, 22, 1)
        assert (box[:, z:z + 1] - slab).abs().max().item() < TOL


def test_crossing_slices_agree_along_their_shared_line():
    across_z = region(100, 200, 317, 40, 40, 1)[:, 0]          # (c, y, x) at z = 317
    across_x = region(121, 200, 300, 1, 40, 40)[:, :, :, 0]    # (c, z, y) at x = 121
    line_a = across_z[:, :, 21]                                # x = 121, all y
    line_b = across_x[:, 17, :]                                # z = 317, all y
    assert (line_a - line_b).abs().max().item() < TOL


def test_deterministic_and_seeded():
    a = solid_block(MODEL, 9, 12, 34, 56, 20, 18, 16)
    b = solid_block(MODEL, 9, 12, 34, 56, 20, 18, 16)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert a[0].shape == (16, 18, 20, 3) and a[0].dtype == np.uint8
    assert a[1].shape == (16, 18, 20) and a[1].dtype == np.uint16
    assert not np.array_equal(a[0], solid_block(MODEL, 10, 12, 34, 56, 20, 18, 16)[0])


def test_tiled_equals_single_shot():
    one = solid_block(MODEL, 5, -30, 40, 10**6, 40, 36, 34, tile=10_000)
    tiled = solid_block(MODEL, 5, -30, 40, 10**6, 40, 36, 34, tile=16)
    for whole, pieces, step in ((one[0], tiled[0], 1), (one[1], tiled[1], 16)):
        assert np.abs(whole.astype(int) - pieces.astype(int)).max() <= step     # float rounding only


def test_cost_does_not_depend_on_position():
    sizes = {(lambda r: r[1] - r[0])(MODEL.in_range(o, o + 64)) for o in (0, 4, 10**6, 10**6 + 4, 2**50, -2**50)}
    assert len(sizes) == 1
    color, _ = solid_block(MODEL, 2, 10**6, -10**6, 2**40, 12, 12, 12)
    assert color.std() > 0


def test_output_depends_only_on_a_bounded_neighbourhood():
    # Change the noise just outside the exact halo: the box must not change at all.
    x0, y0, z0, w, h, d, seed = 8, 12, 16, 14, 12, 10, 3
    need = [MODEL.in_range(s, s + n) for s, n in ((x0, w), (y0, h), (z0, d))]
    pad = 3
    z = solid_input(CFG, seed, *(a - pad for a, _ in need), *(b - a + 2 * pad for a, b in need))
    inner = z[:, pad:-pad, pad:-pad, pad:-pad]
    with torch.no_grad():
        base = MODEL(inner[None])[0]
        noisy = z.clone()
        noisy[:, :pad] += 5.0
        noisy[:, -pad:] += 5.0
        noisy[:, :, :pad] += 5.0
        noisy[:, :, -pad:] += 5.0
        noisy[..., :pad] += 5.0
        noisy[..., -pad:] += 5.0
        wide = MODEL(noisy[None])[0]
    (ox, _), (oy, _), (oz, _) = (MODEL.out_range(a, b) for a, b in need)
    wx, wy, wz = (MODEL.out_range(a - pad, b + pad)[0] for a, b in need)
    crop = lambda t, sx, sy, sz: t[:, z0 - sz:z0 - sz + d, y0 - sy:y0 - sy + h, x0 - sx:x0 - sx + w]
    assert (crop(base, ox, oy, oz) - crop(wide, wx, wy, wz)).abs().max().item() < TOL


def test_the_receptive_field_is_bounded_and_reached():
    # Noise further away than the reported receptive field has no effect; noise inside it does.
    reach = MODEL.receptive_field()
    assert 0 < reach < 200
    a, b = MODEL.in_range(0, 1)
    z = solid_input(CFG, 4, a, a, a, b - a, b - a, b - a)
    with torch.no_grad():
        base = MODEL(z[None])[0]
        changed = z.clone()
        changed[:, 0, 0, 0] += 5.0
        assert (MODEL(changed[None])[0] - base).abs().max().item() > 0


# --- faces on any plane ------------------------------------------------------------------------------

def test_axis_aligned_face_returns_the_voxels():
    color, height = solid_block(MODEL, 6, 40, 50, 60, 24, 20, 1)
    face_color, face_height = solid_face(MODEL, 6, (40, 50, 60), (1, 0, 0), (0, 1, 0), 24, 20)
    assert np.array_equal(face_color, color[0]) and np.array_equal(face_height, height[0])


def test_tilted_face_does_not_depend_on_tiling():
    u = np.array([0.8, 0.0, 0.6])
    v = np.array([0.0, 1.0, 0.0])
    args = (MODEL, 6, (10.25, -4.5, 7.75), u, v, 40, 30)
    one, tiled = solid_face(*args, tile=10_000), solid_face(*args, tile=16)
    assert np.abs(one[0].astype(int) - tiled[0].astype(int)).max() <= 1
    assert np.abs(one[1].astype(int) - tiled[1].astype(int)).max() <= 16


def test_crossing_faces_agree_along_their_shared_line():
    # Two tilted planes through the same line of points read the same values there.
    start, along = np.array([5.5, 6.25, 7.0]), np.array([0.6, 0.8, 0.0])
    first = solid_face(MODEL, 8, start, along, (0.0, 0.0, 1.0), 30, 6)
    second = solid_face(MODEL, 8, start, along, (-0.8, 0.6, 0.0), 30, 6)
    assert np.abs(first[0][0].astype(int) - second[0][0].astype(int)).max() <= 1
    assert np.abs(first[1][0].astype(int) - second[1][0].astype(int)).max() <= 16
