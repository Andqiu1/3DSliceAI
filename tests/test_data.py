import pytest
import torch

from texsynth.data import MAP_KINDS, list_materials, load_exemplar, map_path, random_crops

MATERIALS = list_materials()
CHANNELS = {"diff": 3, "disp": 1, "nor": 3}


def test_materials_are_present():
    assert MATERIALS, "no <material>_diff.png files found in assets/"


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
