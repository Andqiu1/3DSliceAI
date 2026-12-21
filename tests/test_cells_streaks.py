"""Stone cells and streaks: exact crops of larger windows anywhere, the structure they promise, seamless maps from a
model that uses them, and a model grown from an older one computes the same thing until trained."""
import numpy as np
import pytest
import torch

from texsynth.checkpoint import expand_state
from texsynth.maps import generate_maps
from texsynth.model import GenConfig, Generator
from texsynth.noise import N_CELL_FULL, N_CELL_STAGE, N_STREAK, STREAK_DIRS, cell_field, streak_field
from texsynth.region import generate_region_float

SIZES = (16, 32, 64)


@pytest.mark.parametrize("origin", [0, -12_345, 2**40 + 7, -(2**41) + 3])
@pytest.mark.parametrize("stride,full", [(4, True), (2, False), (1, False)])
def test_cells_are_exact_crops_of_any_larger_window(origin, stride, full):
    big = cell_field(5, origin - 37, origin + 11, 120, 90, SIZES, stride=stride, full=full)
    sub = cell_field(5, origin - 37 + 23, origin + 11 + 17, 61, 45, SIZES, stride=stride, full=full)
    assert big.shape[0] == (N_CELL_FULL if full else N_CELL_STAGE) * len(SIZES)
    assert torch.equal(big[:, 17:17 + 45, 23:23 + 61], sub)


def test_one_value_per_cell_with_borders_between():
    f = cell_field(3, 1000, -400, 128, 128, (32,), stride=2, full=True).numpy()
    v, f1, edge = f[0], f[2], f[3]
    assert len(np.unique(v)) > 30                                   # many cells in a 256 px window (2 px cells)
    inside = edge > 0.1
    # neighbouring pixels well inside cells share their cell's value; values change only near borders
    same = (v[:, 1:] == v[:, :-1])
    assert same[inside[:, 1:] & inside[:, :-1]].all()
    assert (edge[:, 1:][~same] <= 2 * 4 / 64 + 1e-6).all() and f1.max() < 1.5   # samples 2 px apart: within 4 px of the border


def test_streaks_are_constant_along_their_direction():
    s = streak_field(9, 2**40, -77, 64, 64, level=1).numpy()
    assert s.shape[0] == N_STREAK
    for k, (a, b) in enumerate(STREAK_DIRS):
        line = s[2 * k]
        for y in range(8, 40):                       # step (-b, a) along the line: same value
            for x in range(8, 40):
                assert line[y + a, x - b] == line[y, x]
        assert len(np.unique(line)) > 20             # and it changes across lines
    big = streak_field(9, 2**40 - 10, -90, 100, 100, level=1)
    assert torch.equal(big[:, 13:77, 10:74], torch.from_numpy(s))


torch.manual_seed(3)
CS = Generator(GenConfig(out_ch=4, cells=SIZES, streaks=True, noise_stages=2)).eval()


@pytest.mark.parametrize("origin", [0, 2**41 + 5])
def test_maps_from_a_cells_and_streaks_model_are_seamless(origin):
    a = generate_maps(CS, 2, origin, origin, 130, 110)
    b = generate_maps(CS, 2, origin + 50, origin + 30, 120, 100)
    for k in ("diffuse", "height", "normal"):
        assert np.abs(a[k][30:110, 50:130].astype(np.int64) - b[k][:80, :80].astype(np.int64)).max() <= 1, k


def test_grown_model_computes_what_the_old_one_did():
    torch.manual_seed(4)
    old = Generator(GenConfig(out_ch=4, noise_stages=2)).eval()
    new = Generator(GenConfig(out_ch=4, noise_stages=2, cells=SIZES, streaks=True)).eval()
    grown = expand_state(old.state_dict(), new)
    assert grown                                                # the first conv of each stage got wider
    code = torch.randn(1, old.cfg.embed_dim)
    a = generate_region_float(old, 7, -300, 900, 70, 60, code=code)
    b = generate_region_float(new, 7, -300, 900, 70, 60, code=code)
    assert torch.allclose(a, b, atol=1e-6)


def test_one_pixel_stage_repeats_the_two_pixel_cells():
    fine = cell_field(8, -2**40 - 3, 77, 50, 40, SIZES, stride=1, full=False)
    coarse = cell_field(8, (-2**40 - 3) // 2, 77 // 2, 27, 22, SIZES, stride=2, full=False)
    up = coarse.repeat_interleave(2, 1).repeat_interleave(2, 2)
    ox, oy = (-2**40 - 3) - 2 * ((-2**40 - 3) // 2), 77 - 2 * (77 // 2)
    assert torch.equal(fine, up[:, oy:oy + 40, ox:ox + 50])


def test_grown_model_can_start_its_new_inputs_at_a_chosen_size():
    torch.manual_seed(5)
    old = Generator(GenConfig(out_ch=4, noise_stages=2)).eval()
    new = Generator(GenConfig(out_ch=4, noise_stages=2, cells=SIZES, streaks=True)).eval()
    expand_state(old.state_dict(), new, new_scale=0.5)
    w0, w = old.state_dict()["body.0.weight"], new.state_dict()["body.0.weight"]
    n = w0.shape[1]
    assert torch.equal(w[:, :n], w0)
    old_norm = w0.pow(2).sum(dim=(0, 2, 3)).sqrt().mean()
    new_norm = w[:, n:].pow(2).sum(dim=(0, 2, 3)).sqrt().mean()
    assert abs(new_norm / old_norm - 0.5) < 0.1
