"""Textures that repeat: the tile has no seam, its parts match, and the seed changes it."""
import torch

from texsynth import tile
from texsynth.model import GenConfig, Generator

UNITS, STRENGTH = (7, 14, 0.5, 0), (0.5, 1.0)


def small():
    torch.manual_seed(1)
    return Generator(GenConfig(noise_ch=4, coarse=((2, 2), (8, 2), (64, 2)), out_ch=4, n_textures=1, widths=(12, 8, 6), plattice=True,
                               plattice_stages=True, noise_stages=3)).eval()


def test_parts_of_a_tile_match_across_its_seam():
    m = small()
    code = m.texture_code(0)
    whole = tile.make(m, code, 5, UNITS, STRENGTH, 0, 0, 128)
    # the same place one period on, and a window that crosses the seam
    again = tile.make(m, code, 5, UNITS, STRENGTH, tile.PERIOD, -tile.PERIOD, 128)
    assert torch.allclose(whole, again, atol=1e-5)
    over = tile.make(m, code, 5, UNITS, STRENGTH, tile.PERIOD - 64, -64, 128)
    assert torch.allclose(over[:, 64:, 64:], whole[:, :64, :64], atol=1e-5)


def test_the_seed_changes_the_tile():
    m = small()
    a, b = (tile.make(m, m.texture_code(0), s, UNITS, STRENGTH, 0, 0, 64) for s in (5, 6))
    assert (a - b).abs().max() > 1e-3


def test_rows_and_units_fit_the_tile():
    for name, (across, down, bond, _) in tile.UNITS.items():
        assert abs(down * bond - round(down * bond)) < 1e-9, name
