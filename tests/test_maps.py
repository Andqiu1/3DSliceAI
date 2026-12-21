"""Diffuse + displacement + normals from one model (texsynth.maps): seamless on every map, normals tied to height."""
import numpy as np
import pytest
import torch
from PIL import Image

from texsynth.maps import fit_strength, generate_maps, lit, load_height
from texsynth.model import GenConfig, Generator
from texsynth.normals import encode_normals, normals_from_height
from texsynth.noise import N_PL
from texsynth.region import generate_region_float

torch.manual_seed(0)
MODEL = Generator(GenConfig(out_ch=4)).eval()            # random weights: guarantees must hold for ANY weights
torch.manual_seed(1)
STAGED = Generator(GenConfig(out_ch=4, plattice=True, plattice_stages=True, noise_stages=4)).eval()
PL = [6400, 2880, 0.5, 0, 1, 1]                          # a running-bond lattice: 100 x 45 px bricks


def lsb(a, b):
    return np.abs(a.astype(np.int64) - b.astype(np.int64))


@pytest.mark.parametrize("origin", [0, 10**6, -777_777, 2**40 + 3])
def test_all_three_maps_agree_where_regions_overlap(origin):
    a = generate_maps(MODEL, 7, origin + 3, origin - 5, 150, 121)
    b = generate_maps(MODEL, 7, origin + 70, origin + 41, 140, 133)
    for k in ("diffuse", "height", "normal"):
        pa = a[k][46:121, 67:150]
        pb = b[k][:121 - 46, :150 - 67]
        assert pa.shape == pb.shape and pa.size > 0
        assert lsb(pa, pb).max() <= 1, k                  # float noise can flip the last bit, nothing more
        assert (pa != pb).mean() < 2e-2, k


def test_maps_seam_with_the_stage_lattice_and_noise_at_huge_offsets():
    o = 2**41 + 17
    kw = dict(lattice_params=PL)
    a = generate_maps(STAGED, 3, o, o, 130, 110, **kw)
    b = generate_maps(STAGED, 3, o + 50, o + 30, 120, 100, **kw)
    for k in ("diffuse", "height", "normal"):
        assert lsb(a[k][30:110, 50:130], b[k][:80, :80]).max() <= 1, k


def test_tiled_maps_equal_one_shot():
    one = generate_maps(MODEL, 5, -100, 40, 200, 170, tile=10_000)
    tiled = generate_maps(MODEL, 5, -100, 40, 200, 170, tile=64)
    for k in one:
        assert lsb(one[k], tiled[k]).max() <= 1, k


def test_normals_are_the_slope_of_the_generated_height():
    """The normal map is computed from exactly the height the model generates (grown by one pixel), so the two
    maps cannot disagree, including along the region border."""
    x0, y0, w, h, s = 1000, -300, 90, 70, 9.0
    m = generate_maps(MODEL, 2, x0, y0, w, h, normal_strength=s)
    hf = generate_region_float(MODEL, 2, x0 - 1, y0 - 1, w + 2, h + 2)[3].double()
    want = (encode_normals(normals_from_height(hf, s)).permute(1, 2, 0) * 255 + 0.5).floor().clamp(0, 255).byte().numpy()
    assert lsb(m["normal"], want).max() <= 1
    want_h = (hf[1:-1, 1:-1].clamp(0, 1) * 65535 + 0.5).floor().numpy()
    assert np.abs(m["height"].astype(np.float64) - want_h).max() <= 1


def test_stronger_normals_tilt_more_and_flat_height_points_up():
    m1 = generate_maps(MODEL, 2, 0, 0, 64, 64, normal_strength=1.0)
    m8 = generate_maps(MODEL, 2, 0, 0, 64, 64, normal_strength=8.0)
    assert m8["normal"][..., 2].mean() < m1["normal"][..., 2].mean()      # blue = how straight up the normal points
    flat = encode_normals(normals_from_height(torch.full((10, 10), 0.3, dtype=torch.float64), 5.0))
    assert torch.allclose(flat[:, 0, 0], torch.tensor([0.5, 0.5, 1.0], dtype=torch.float64))


def test_the_height_channel_is_required():
    with pytest.raises(ValueError, match="height"):
        generate_maps(Generator(GenConfig()).eval(), 1, 0, 0, 32, 32)


def test_colour_correction_touches_diffuse_only():
    A, b = torch.eye(3, dtype=torch.float64) * 0.5, torch.full((3,), 0.25, dtype=torch.float64)
    plain = generate_maps(MODEL, 4, 10, 10, 48, 48)
    fixed = generate_maps(MODEL, 4, 10, 10, 48, 48, color=(A, b))
    assert np.array_equal(plain["height"], fixed["height"]) and np.array_equal(plain["normal"], fixed["normal"])
    assert not np.array_equal(plain["diffuse"], fixed["diffuse"])


@pytest.mark.parametrize("mode", ["I;16", "L", "RGB", "RGBA"])
def test_height_maps_load_from_every_stored_format(tmp_path, mode):
    """Poly Haven stores height as 16-bit grey, or 8-bit grey in L, RGB or RGBA files."""
    ramp8 = np.tile(np.arange(256, dtype=np.uint8), (4, 1))
    p = tmp_path / "h.png"
    if mode == "I;16":
        Image.fromarray(ramp8.astype(np.uint16) * 257).save(p)
    else:
        Image.fromarray(ramp8).convert(mode).save(p)
    hgt = load_height(p)
    assert hgt.shape == (4, 256) and hgt.dtype == np.float32
    assert np.allclose(hgt, ramp8 / 255.0, atol=1e-6)


def test_fitted_strength_recovers_the_strength_that_made_the_normals():
    rng = np.random.default_rng(0)
    hgt = torch.nn.functional.avg_pool2d(torch.from_numpy(rng.random((1, 1, 200, 200))), 9, 1, 4)[0, 0].numpy()
    from texsynth.maps import exemplar_height
    nm = encode_normals(normals_from_height(exemplar_height(hgt), 7.0)).permute(1, 2, 0).numpy()
    nm = np.pad(nm, ((1, 1), (1, 1), (0, 0)), mode="edge")
    assert abs(fit_strength(hgt * 0.3 + 0.2, nm) - 7.0) < 0.05          # the stored scale does not matter


def test_lit_render_follows_the_light():
    diffuse = np.full((8, 8, 3), 200, np.uint8)
    tilted = np.zeros((8, 8, 3), np.uint8); tilted[..., 0] = 218; tilted[..., 1] = 128; tilted[..., 2] = 218  # faces +x
    assert lit(diffuse, tilted, light=(1, 0, 0.5)).mean() > lit(diffuse, tilted, light=(-1, 0, 0.5)).mean()


def test_colour_height_loss_sees_a_flipped_relief():
    """Bright = high in the exemplar; the same maps with the height flipped (every edge kept) must cost a lot."""
    from texsynth.loss import color_height_corr, color_height_loss
    torch.manual_seed(0)
    lum = torch.nn.functional.avg_pool2d(torch.rand(2, 1, 96, 96), 5, 1, 2)
    ref = torch.cat([lum.expand(-1, 3, -1, -1) * 0.8 + 0.1, lum], 1)
    flipped = torch.cat([ref[:, :3], 1 - ref[:, 3:]], 1)
    assert (color_height_corr(ref) > 0.9).all() and (color_height_corr(flipped) < -0.9).all()
    assert color_height_loss(ref, ref).item() < 1e-6
    assert color_height_loss(flipped, ref).item() > 1.8


def test_slope_loss_sees_a_height_that_is_too_smooth():
    from texsynth.loss import slope_loss
    torch.manual_seed(0)
    h = torch.rand(2, 1, 96, 96)
    smooth = torch.nn.functional.avg_pool2d(h, 5, 1, 2)
    assert slope_loss(h, h).item() < 1e-6
    assert slope_loss(smooth, h).item() > 0.5


def test_estimated_strength_follows_the_shading_and_ignores_the_region():
    from texsynth.maps import estimate_strength, texture_strength
    rng = np.random.default_rng(1)
    h = rng.random((64, 64)); lum = rng.random((64, 64, 3)) * 0.5
    s = estimate_strength(lum, h)
    assert abs(estimate_strength(lum * 2, h) - 2 * s) < 1e-9          # twice the shading contrast: twice as steep
    assert abs(estimate_strength(lum, h * 2) - s / 2) < 1e-9          # the same shading over twice the height range
    a = texture_strength(MODEL, 3)
    assert a > 0 and a == texture_strength(MODEL, 3)                 # one value per texture, whatever is drawn
