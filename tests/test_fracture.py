"""The fracture model: the break is the least-cost surface through a slab."""
import pytest
import torch

from texsynth.fracture import (_gradient, _gradient_transpose, break_field, break_surface, flat_surface,
                               height_field_energy, surface_energy, surface_height)

D, H, W = 16, 32, 32
STEPS = (300, 150, 80)


def best_flat(toughness, anisotropy=(1.0, 1.0, 1.0)):
    depth = toughness.shape[0]
    return min(surface_energy(flat_surface(*toughness.shape, level), toughness, anisotropy) for level in range(1, depth))


def test_the_two_difference_operators_are_transposes():
    torch.manual_seed(0)
    u, w = torch.randn(6, 8, 10, dtype=torch.float64), torch.randn(3, 6, 8, 10, dtype=torch.float64)
    assert float((_gradient(u) * w).sum()) == pytest.approx(float((u * _gradient_transpose(w)).sum()), abs=1e-9)


def test_a_flat_break_costs_its_area_times_the_toughness():
    toughness = torch.full((D, H, W), 2.0)
    assert surface_energy(flat_surface(D, H, W, 5), toughness) == pytest.approx(2.0 * H * W)
    # Facing the costly direction is what counts: a flat break faces z.
    assert surface_energy(flat_surface(D, H, W, 5), toughness, (9.0, 9.0, 1.0)) == pytest.approx(2.0 * H * W)
    assert surface_energy(flat_surface(D, H, W, 5), toughness, (1.0, 1.0, 3.0)) == pytest.approx(6.0 * H * W)


def test_the_break_follows_a_weak_layer():
    toughness = torch.ones(D, H, W)
    toughness[5] = 0.2                       # the bonds between layers 5 and 6 are weak
    height = break_surface(toughness, iterations=STEPS)
    assert height.shape == (H, W)
    assert (height - 5.5).abs().max().item() < 0.6


def test_the_break_steps_between_two_weak_layers():
    toughness = torch.ones(D, H, W)
    toughness[4, :, :16] = 0.2
    toughness[10, :, 16:] = 0.2
    height = break_surface(toughness, iterations=STEPS)
    assert height[:, 4:12].mean().item() == pytest.approx(4.5, abs=0.7)
    assert height[:, 20:28].mean().item() == pytest.approx(10.5, abs=0.7)


def test_the_break_costs_no_more_than_any_flat_break():
    torch.manual_seed(1)
    coarse = torch.randn(1, 1, D // 4, H // 4, W // 4)
    toughness = torch.exp(0.9 * torch.nn.functional.interpolate(coarse, scale_factor=4, mode="trilinear")[0, 0])
    field = break_field(toughness, iterations=(600, 300, 150))
    assert surface_energy(field, toughness) < 0.95 * best_flat(toughness)
    # The same holds for the height map that is kept, costed from its own slopes instead of the field.
    height = surface_height(field)
    flat_costs = [height_field_energy(torch.full((H, W), level + 0.5), toughness) for level in range(D - 1)]
    assert min(flat_costs) == pytest.approx(best_flat(toughness), rel=1e-5)           # the two measures agree
    assert height_field_energy(height, toughness) < 0.97 * min(flat_costs)
    assert 0.0 < height.min().item() and height.max().item() < D - 1
    assert height.std().item() > 0.3                                                  # it is not flat


def test_costly_fibres_keep_the_break_level_along_them():
    # Columns of weak points that differ from one x to the next: with no preferred direction the
    # break visits them; when stepping along x costs more, it stays level along x.
    torch.manual_seed(2)
    coarse = torch.randn(1, 1, D // 2, H // 2, W // 2)
    toughness = torch.exp(1.2 * torch.nn.functional.interpolate(coarse, scale_factor=2, mode="trilinear")[0, 0])
    free = break_surface(toughness, iterations=STEPS)
    fibred = break_surface(toughness, (12.0, 1.0, 1.0), iterations=STEPS)
    change_along_x = lambda h: (torch.roll(h, -1, 1) - h).abs().mean().item()
    assert change_along_x(fibred) < 0.5 * change_along_x(free)


def test_the_sides_wrap_around():
    # Moving the slab sideways, with wrap-around, moves the break with it.
    torch.manual_seed(3)
    coarse = torch.randn(1, 1, D // 4, H // 4, W // 4)
    toughness = torch.exp(0.9 * torch.nn.functional.interpolate(coarse, scale_factor=4, mode="trilinear")[0, 0])
    height = break_surface(toughness, iterations=STEPS)
    shifted = break_surface(torch.roll(toughness, (8, 12), (1, 2)), iterations=STEPS)
    assert (torch.roll(height, (8, 12), (0, 1)) - shifted).abs().max().item() < 0.1     # float rounding only


def test_same_slab_same_break():
    toughness = torch.rand(D, H, W) + 0.5
    assert torch.equal(break_surface(toughness, iterations=(40, 20, 10)), break_surface(toughness, iterations=(40, 20, 10)))


def test_bad_slabs_are_refused():
    with pytest.raises(ValueError):
        break_surface(torch.ones(15, 32, 32))                # not divisible by 4
    with pytest.raises(ValueError):
        break_surface(torch.zeros(16, 32, 32))               # toughness must be positive
