"""Normal maps from height: convention, calibration against the photographed normal maps, cut halves."""
import numpy as np
import pytest
import torch

from texsynth.data import list_materials, load_color_and_height, load_exemplar, map_path
from texsynth.normals import (angle_between, decode_normals, encode_normals, fit_normal_strength, flip_normals,
                              normal_map_uint8, normals_from_height)


def ramp(dx, dy, size=16):
    """Height that rises `dx` per pixel to the right and `dy` per pixel upward (rows run downward)."""
    rows, cols = torch.meshgrid(torch.arange(size, dtype=torch.float64), torch.arange(size, dtype=torch.float64),
                                indexing="ij")
    return dx * cols - dy * rows


def test_flat_height_points_straight_out():
    normals = normals_from_height(torch.full((9, 11), 0.3), strength=20.0)
    assert normals.shape == (3, 7, 9)
    assert torch.allclose(normals, torch.tensor([0.0, 0.0, 1.0]).view(3, 1, 1).expand_as(normals))


def test_opengl_convention():
    # A surface rising to the right leans its normal to the left (-X); rising upward leans it down (-Y).
    right = normals_from_height(ramp(0.5, 0.0))
    assert (right[0] < 0).all() and torch.allclose(right[1], torch.zeros_like(right[1])) and (right[2] > 0).all()
    up = normals_from_height(ramp(0.0, 0.5))
    assert (up[1] < 0).all() and torch.allclose(up[0], torch.zeros_like(up[0]))
    assert torch.allclose(right.norm(dim=0), torch.ones(14, 14, dtype=torch.float64))


def test_strength_scales_the_slope():
    slope = normals_from_height(ramp(0.1, 0.0), strength=3.0)
    assert torch.allclose(-slope[0] / slope[2], torch.full((14, 14), 0.3, dtype=torch.float64))


def test_encode_and_decode_round_trip():
    normals = normals_from_height(torch.rand(20, 20, dtype=torch.float64), strength=4.0)
    encoded = encode_normals(normals)
    assert 0.0 <= encoded.min() and encoded.max() <= 1.0
    assert torch.allclose(decode_normals(encoded), normals)


@pytest.mark.parametrize("strength", [0.5, 7.0, 40.0])
def test_fit_recovers_the_strength_a_normal_map_was_made_with(strength):
    torch.manual_seed(1)
    height = torch.nn.functional.avg_pool2d(torch.rand(1, 1, 80, 80, dtype=torch.float64), 5, stride=1)[0, 0]
    normal_map = torch.nn.functional.pad(encode_normals(normals_from_height(height, strength)), (1, 1, 1, 1))
    assert fit_normal_strength(height, normal_map) == pytest.approx(strength, rel=1e-6)


def test_angle_between():
    a = torch.tensor([0.0, 0.0, 1.0]).view(3, 1, 1)
    b = torch.tensor([1.0, 0.0, 0.0]).view(3, 1, 1)
    assert angle_between(a, a).item() == pytest.approx(0.0, abs=1e-3)
    assert angle_between(a, b).item() == pytest.approx(90.0, abs=1e-3)


def test_uint8_map_reads_uint16_and_float_heights_alike():
    rng = np.random.default_rng(0)
    height = rng.integers(0, 65536, (12, 15), dtype=np.uint16)
    from_int = normal_map_uint8(height, 3.0)
    from_float = normal_map_uint8(height.astype(np.float64) / 65535.0, 3.0)
    assert from_int.shape == (10, 13, 3) and from_int.dtype == np.uint8
    assert np.array_equal(from_int, from_float)
    assert (from_int[..., 2] >= 128).all()                 # normals never point into the surface


def test_the_other_half_of_a_cut_sees_reversed_slopes():
    # The far half looks at the same surface from behind, so its height is the negative: same pixel grid.
    rng = np.random.default_rng(1)
    height = rng.random((20, 20))
    near, far = normal_map_uint8(height, 5.0), normal_map_uint8(1.0 - height, 5.0)
    assert np.abs(flip_normals(near).astype(int) - far.astype(int)).max() <= 1
    assert np.array_equal(flip_normals(flip_normals(near)), near)
    assert np.array_equal(flip_normals(near)[..., 2], near[..., 2])


@pytest.mark.parametrize("material", [m for m in list_materials() if m != "pine"])
def test_normals_from_the_real_height_explain_the_photographed_normal_map(material):
    # Map consistency (roadmap.md): the exemplar's normal map is largely the slope of its height map, up
    # to one strength per material.  The photographed normals also carry fine detail the height map does
    # not (soil and trail are 15 to 17 degrees off on average), so the check is against a flat surface.
    # Pine is left out: its height map is flat to within noise and the fitted strength is zero.
    stack, _ = load_color_and_height(material)
    target = decode_normals(load_exemplar(map_path(material, "nor")))[..., 1:-1, 1:-1]
    strength = fit_normal_strength(stack[3], load_exemplar(map_path(material, "nor")))
    assert strength > 0
    fitted = angle_between(normals_from_height(stack[3], strength), target).mean().item()
    flat = angle_between(normals_from_height(stack[3], 0.0), target).mean().item()
    assert fitted < 0.8 * flat
