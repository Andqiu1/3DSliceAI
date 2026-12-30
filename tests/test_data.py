import pytest
import torch

from texsynth.data import (MAP_KINDS, list_materials, load_color_and_height, load_exemplar, map_path,
                           random_crops, stretch_to_unit)

MATERIALS = list_materials()
CHANNELS = {"diff": 3, "disp": 1, "nor": 3}


def test_materials_are_present():
    assert MATERIALS, "no <material>_diff.png files found in assets/materials/"


@pytest.mark.parametrize("kind", MAP_KINDS)
@pytest.mark.parametrize("material", MATERIALS)
def test_load_exemplar_gives_unit_range_chw(material, kind):
    exemplar = load_exemplar(map_path(material, kind))
    assert exemplar.dtype == torch.float32
    assert exemplar.ndim == 3
    assert exemplar.shape[0] == CHANNELS[kind]
    assert 0.0 <= exemplar.min() and exemplar.max() <= 1.0
    assert exemplar.std() > 0


def test_height_maps_keep_16_bit_precision():
    exemplar = load_exemplar(map_path(MATERIALS[0], "disp"))
    assert torch.unique(exemplar).numel() > 256


def test_map_path_rejects_unknown_kind():
    with pytest.raises(ValueError):
        map_path("marble", "rough")


def test_random_crops_shape_and_seeding():
    exemplar = torch.rand(3, 64, 48)
    first = random_crops(exemplar, 16, 5, generator=torch.Generator().manual_seed(7))
    again = random_crops(exemplar, 16, 5, generator=torch.Generator().manual_seed(7))
    assert first.shape == (5, 3, 16, 16)
    assert torch.equal(first, again)


def test_random_crops_can_reach_every_edge():
    exemplar = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
    crops = random_crops(exemplar, 2, 200, generator=torch.Generator().manual_seed(0))
    assert crops.min() == 0 and crops.max() == 15


def test_random_crops_rejects_oversized_crop():
    with pytest.raises(ValueError):
        random_crops(torch.rand(1, 8, 8), 9, 1)


def test_stretch_to_unit_fills_the_range_and_reports_it():
    height = torch.linspace(0.40, 0.60, 1001).reshape(1, 1, 1001)
    stretched, (lo, hi) = stretch_to_unit(height)
    assert lo == pytest.approx(0.402, abs=1e-4) and hi == pytest.approx(0.598, abs=1e-4)
    assert stretched.min() == 0.0 and stretched.max() == 1.0
    assert stretched[0, 0, 500] == pytest.approx(0.5, abs=1e-3)


def test_stretch_to_unit_rejects_a_flat_map():
    with pytest.raises(ValueError):
        stretch_to_unit(torch.full((1, 8, 8), 0.5))


@pytest.mark.parametrize("material", MATERIALS)
def test_color_and_height_stack_is_aligned_and_uses_the_full_height_range(material):
    stack, (lo, hi) = load_color_and_height(material)
    color = load_exemplar(map_path(material, "diff"))
    assert stack.shape == (4, *color.shape[1:]) and stack.dtype == torch.float32
    assert torch.equal(stack[:3], color)
    assert 0.0 <= lo < hi <= 1.0
    assert stack[3].min() == 0.0 and stack[3].max() == 1.0


def test_color_and_break_stack_reads_the_simulated_maps(tmp_path):
    import json
    import numpy as np
    from PIL import Image
    from texsynth.data import has_end_grain, load_color_and_break
    rng = np.random.default_rng(0)
    photos, folder = tmp_path / "materials", tmp_path / "fracture"
    photos.mkdir()
    folder.mkdir()
    Image.fromarray(rng.integers(0, 256, (8, 12, 3), dtype=np.uint8)).save(photos / "oak_diff.png")
    Image.fromarray(rng.integers(0, 65536, (8, 12), dtype=np.uint16)).save(folder / "oak_frac.png")
    Image.fromarray(rng.integers(0, 256, (8, 12, 3), dtype=np.uint8)).save(folder / "oak_end_diff.png")
    Image.fromarray(rng.integers(0, 65536, (8, 12), dtype=np.uint16)).save(folder / "oak_end_frac.png")
    (folder / "index.json").write_text(json.dumps({"oak": {"voxels_per_unit": 31.5}, "oak_end": {"voxels_per_unit": 31.5}}))
    stack, voxels = load_color_and_break("oak", tmp_path)
    assert stack.shape == (4, 8, 12) and voxels == 31.5
    assert 0.0 <= stack.min() and stack.max() <= 1.0
    end, _ = load_color_and_break("oak", tmp_path, end_grain=True)
    assert end.shape == (4, 8, 12) and not torch.equal(end, stack)
    assert has_end_grain("oak", tmp_path) and not has_end_grain("marble", tmp_path)


def test_color_and_break_needs_the_simulated_maps(tmp_path):
    from texsynth.data import load_color_and_break
    with pytest.raises(FileNotFoundError):
        load_color_and_break("marble", tmp_path)
