"""The fracture network: the toughness it reads, the energy it is scored by, and strikes on objects."""
import json

import numpy as np
import pytest
import torch

from texsynth.fracnet import STRIDE, Fracture, FractureNet, surface_cost
from texsynth.fracture import break_surface_open, height_field_energy
from texsynth.objects import HEIGHT_MAX, FaceSource, Piece, new_object
from texsynth.toughness import grain_gap, smooth_noise, stone_toughness

from test_objects import PPU, SIZE, SOLID, block, random_points

torch.manual_seed(3)
DEPTH = 8
NET = FractureNet(DEPTH, widths=(8, 8, 12), dilations=(1, 2))
with torch.no_grad():
    NET.out.weight.mul_(40.0)                      # an untrained network: make its answers large enough to see
FRACTURE = Fracture(NET, {"kind": "fracture", "luminance": {"marble": (0.2, 0.8)}, "disorder": 0.6})
LUMINANCE = (0.2, 0.8)


def base():
    return FaceSource.solid(SOLID, tile=32)


def broken():
    return FaceSource.broken(base(), FRACTURE, "marble")


def struck(energy=1.0, point=(0.02, 0.1, -0.05)):
    """A block struck once, with the cut at true scale: the slab is as thick as the cut is deep."""
    return block().hammer(point, (1, 0.2, 0.1), depth=DEPTH / PPU, energy=energy)


# --- toughness ------------------------------------------------------------------------------------------

def test_hashed_structure_is_the_same_in_any_window_and_far_away():
    for u0, v0 in ((0, 0), (1_000_003, -2_000_001)):
        whole = grain_gap(5, 1, u0, v0, (8, 40, 56), (16, 16, 16))
        part = grain_gap(5, 1, u0 + 12, v0 + 9, (8, 20, 24), (16, 16, 16))
        assert torch.equal(whole[:, 9:29, 12:36], part) and whole.min() >= 0
        whole = smooth_noise(5, 2, u0, v0, (8, 40, 56), (4, 8, 8))
        part = smooth_noise(5, 2, u0 + 12, v0 + 9, (8, 20, 24), (4, 8, 8))
        assert torch.equal(whole[:, 9:29, 12:36], part) and whole.abs().max() <= 1
    assert not torch.equal(grain_gap(5, 1, 0, 0, (8, 16, 16), (8, 8, 8)), grain_gap(6, 1, 0, 0, (8, 16, 16), (8, 8, 8)))


def test_toughness_is_positive_follows_the_color_and_is_the_same_in_any_window():
    color = torch.rand(3, 48, 64)
    whole = stone_toughness(color, 9, 700, -300, DEPTH, LUMINANCE)
    assert whole.shape == (DEPTH, 48, 64) and (whole > 0).all()
    part = stone_toughness(color[:, 8:40, 16:48], 9, 716, -292, DEPTH, LUMINANCE)
    assert torch.equal(whole[:, 9:39, 17:47], part[:, 1:-1, 1:-1])       # all but the rim, which the blur of the seams reaches
    dark = stone_toughness(torch.full((3, 48, 64), 0.2), 9, 700, -300, DEPTH, LUMINANCE)
    pale = stone_toughness(torch.full((3, 48, 64), 0.8), 9, 700, -300, DEPTH, LUMINANCE)
    assert torch.allclose(dark, 0.2 * pale)                              # a dark vein is a weak seam


def test_a_strike_weakens_the_stone_around_it():
    color = torch.full((3, 64, 64), 0.8)
    plain = stone_toughness(color, 9, 0, 0, DEPTH, LUMINANCE)
    hit = stone_toughness(color, 9, 0, 0, DEPTH, LUMINANCE, strikes=[(32.0, 32.0, 1.0)])
    hard = stone_toughness(color, 9, 0, 0, DEPTH, LUMINANCE, strikes=[(32.0, 32.0, 4.0)])
    ratio = hit / plain
    assert (ratio <= 1.0 + 1e-6).all() and ratio[:, 32, 32].max() < 0.75 and ratio[:, 0, 0].min() > 0.9
    assert ratio[DEPTH // 2, 32, 32] < 0.2 < ratio[0, 32, 32]            # the notch is at the plane
    assert (hard / plain).mean() < ratio.mean()                          # a harder blow shatters more


# --- the energy -----------------------------------------------------------------------------------------

def test_cost_of_a_surface():
    even = torch.ones(1, DEPTH, 12, 12)
    flat = torch.full((1, 12, 12), DEPTH / 2.0)
    assert float(surface_cost(flat, even)) == pytest.approx(1.0)
    ramp = flat + torch.arange(12.0).view(1, 1, 12) * 0.1
    assert float(surface_cost(ramp, even)) == pytest.approx((1 + 0.1 ** 2) ** 0.5)
    layered = even.clone()
    layered[:, 2] = 0.25                                                 # a weak layer
    through = torch.full((1, 12, 12), 2.5)                               # a break between layers 2 and 3 pays layer 2
    assert float(surface_cost(through, layered)) == pytest.approx(0.25)
    # Same numbers as the solver's own check, away from the border.
    toughness = torch.rand(DEPTH, 12, 12) + 0.5
    height = torch.full((12, 12), 3.3)
    assert float(surface_cost(height[None], toughness[None])) == pytest.approx(
        float(toughness[2:4, :-1, :-1].mul(torch.tensor([0.2, 0.8]).view(2, 1, 1)).sum(0).mean()), rel=1e-5)
    zigzag = flat + (torch.arange(12) % 2).view(1, 1, 12) * 1.0        # roughness between neighbours is paid for
    assert float(surface_cost(zigzag, even)) == pytest.approx(2 ** 0.5)
    assert height_field_energy(height, toughness) == pytest.approx(
        float((toughness[2] * 0.2 + toughness[3] * 0.8).sum()), rel=1e-5)


def test_lowering_the_cost_finds_the_weak_layer():
    """The energy is a usable training signal: following its slope moves a surface into a weak layer."""
    toughness = torch.ones(1, DEPTH, 16, 16)
    toughness[:, 5] = 0.3
    height = torch.full((1, 16, 16), 4.6, requires_grad=True)
    start = float(surface_cost(height, toughness).detach())
    for _ in range(60):
        cost = surface_cost(height, toughness)
        (slope,) = torch.autograd.grad(cost, height)
        height = (height - 20.0 * slope).detach().requires_grad_(True)
    assert float(surface_cost(height, toughness).detach()) < 0.5 * start
    assert float(height[0, 4:-4, 4:-4].mean().detach()) == pytest.approx(5.5, abs=0.3)


def test_solver_breaks_an_open_slab_along_its_weak_layer():
    toughness = torch.ones(DEPTH, 16, 16)
    toughness[2] = 0.2
    height = break_surface_open(toughness, iterations=(200, 100, 50))
    assert height.shape == (16, 16) and float((height - 2.5).abs().mean()) < 0.6


# --- the network ----------------------------------------------------------------------------------------

def test_network_is_local_and_has_no_normalization():
    assert not any(isinstance(m, (torch.nn.modules.batchnorm._NormBase, torch.nn.GroupNorm, torch.nn.LayerNorm))
                   for m in NET.modules())
    x = torch.randn(1, DEPTH, 64, 96)
    with torch.no_grad():
        y = NET(x)
        assert y.shape == (1, 64, 96)
        shifted = NET(torch.roll(x, (2 * STRIDE, -3 * STRIDE), (2, 3)))
        other = x.clone()
        other[..., :8, :8] += 1.0                                        # change one corner
        z = NET(other)
    moved = torch.roll(y, (2 * STRIDE, -3 * STRIDE), (1, 2))
    assert torch.allclose(shifted[:, 24:40, 36:60], moved[:, 24:40, 36:60], atol=1e-5)   # same answer wherever the slab sits
    assert not torch.equal(y[:, :8, :8], z[:, :8, :8]) and torch.equal(y[:, 48:, 72:], z[:, 48:, 72:])
    with pytest.raises(ValueError):
        NET(torch.randn(1, DEPTH, 30, 32))


def test_prediction_fits_any_face_size_and_stays_in_the_slab(tmp_path):
    slab = stone_toughness(torch.rand(3, 37, 50), 4, 10, 20, DEPTH, LUMINANCE)
    above = FRACTURE.predict(slab)
    assert above.shape == (37, 50) and above.abs().max() <= DEPTH / 2 - 0.5 and above.std() > 0
    path = tmp_path / "model.pt"
    torch.save(dict(FRACTURE.meta, cfg=NET.config(), state=NET.state_dict()), path)
    again = Fracture.load(path)
    assert torch.equal(again.predict(slab), above) and again.handles("marble") and not again.handles("pine")
    with pytest.raises(ValueError):
        again.slab(np.zeros((8, 8, 3), np.uint8), "pine", 1, 0, 0)


# --- strikes on objects ---------------------------------------------------------------------------------

def test_a_strike_is_recorded_and_survives_json():
    below, above = struck(energy=1.5)
    cut = below.sides[0][0]
    assert cut == above.sides[0][0] and cut.strike[2] == 1.5
    u0, v0, w, h = cut.region
    window = below.face_window(0)
    assert u0 % 8 == v0 % 8 == w % 8 == h % 8 == 0
    assert u0 <= window[0] and v0 <= window[1] and u0 + w >= window[0] + window[2] and v0 + h >= window[1] + window[3]
    assert u0 <= cut.strike[0] <= u0 + w and v0 <= cut.strike[1] <= v0 + h      # the blow landed on the struck face
    again = Piece.from_dict(json.loads(json.dumps(below.to_dict())))
    assert again == below and again.sides[0][0].strike == cut.strike
    plain = block().hammer((0.02, 0.1, -0.05), (1, 0.2, 0.1))[0]
    assert plain.sides[0][0].strike is None and "strike" not in plain.to_dict()["cuts"][0]
    with pytest.raises(ValueError):
        block().hammer((0, 0, 0), (1, 0, 0), energy=0.0)
    with pytest.raises(ValueError):
        FaceSource.broken(base(), FRACTURE, "pine")


def test_the_network_shapes_a_struck_cut_and_only_a_struck_cut():
    below, above = struck()
    net_face, solid_face = below.cut_face(0, broken()), below.cut_face(0, base())
    assert np.array_equal(net_face.color, solid_face.color)             # the color still comes from the solid
    assert not np.array_equal(net_face.height, solid_face.height)
    cut = below.sides[0][0]
    u0, v0, w, h = cut.region
    color, _ = base().window(cut.plane, below.seed, u0, v0, w, h)
    import zlib
    grains = zlib.crc32(repr((7, cut.plane.normal_q, cut.plane.offset_px)).encode())
    above_plane = FRACTURE.predict(FRACTURE.slab(color, "marble", grains, u0, v0, [cut.strike])).numpy()
    expect = np.rint((above_plane / DEPTH + 0.5) * HEIGHT_MAX).astype(np.uint16)
    rows, cols = net_face.height.shape
    assert np.array_equal(net_face.height, expect[net_face.v0 - v0:net_face.v0 - v0 + rows,
                                                  net_face.u0 - u0:net_face.u0 - u0 + cols])
    plain = block().hammer((0.02, 0.1, -0.05), (1, 0.2, 0.1), depth=DEPTH / PPU)[0]
    assert np.array_equal(plain.cut_face(0, broken()).height, plain.cut_face(0, base()).height)
    saw = block().saw((0.02, 0.1, -0.05), (1, 0.2, 0.1))[0]
    assert (saw.cut_face(0, broken()).height == HEIGHT_MAX // 2 + 1).all()


def test_pieces_of_a_struck_cut_fit():
    source = broken()
    below, above = struck()
    points = random_points()
    inside = np.stack([piece.inside(points, source) for piece in (below, above)])
    assert (inside.sum(0) == 1).all()
    flat = np.stack([piece.inside(points) for piece in (below, above)])
    assert (inside != flat).any()                                        # the predicted relief moves points across
    a, b = below.cut_face(0, source), above.cut_face(0, source)
    assert (a.u0, a.v0) == (b.u0, b.v0) and np.array_equal(a.height, b.height) and np.array_equal(a.color, b.color)
    assert np.array_equal(a.mask, b.mask) and (a.side, b.side) == (-1, 1)


def test_a_later_cut_splits_a_struck_face_and_a_piece_can_be_struck_again():
    source = broken()
    below, above = struck()
    left, right = below.saw((0, 0, 0.03), (0, 0.1, 1))
    lower, upper = above.hammer((0.12, 0.0, 0.0), (0.2, 1, 0.1), depth=DEPTH / PPU, energy=0.6)
    pieces = [left, right, lower, upper]
    points = random_points(seed=1)
    assert (np.stack([piece.inside(points, source) for piece in pieces]).sum(0) == 1).all()
    whole = below.cut_face(0, source)
    parts = [piece.cut_face(0, source) for piece in (left, right)]
    for part in parts:                                                   # the same surface, however it is divided
        rows, cols = np.nonzero(part.mask)
        assert np.array_equal(part.height[rows, cols],
                              whole.height[rows + part.v0 - whole.v0, cols + part.u0 - whole.u0])
    assert lower.sides[1][0].region != lower.sides[0][0].region
    second = lower.cut_face(1, source)
    assert second is not None and second.height.std() > 0


def test_where_and_how_hard_the_blow_lands_changes_the_break():
    source = broken()
    faces = [pieces[0].cut_face(0, source) for pieces in
             (struck(1.0), struck(1.0, point=(0.049, -0.12, 0.1)), struck(3.0))]     # the second blow: same plane, elsewhere
    assert faces[0].height.shape == faces[1].height.shape == faces[2].height.shape
    assert not np.array_equal(faces[0].height, faces[1].height)
    assert not np.array_equal(faces[0].height, faces[2].height)
    again = struck(1.0)[0].cut_face(0, broken())                        # the same record gives the same break
    assert np.array_equal(faces[0].height, again.height)
    other = new_object("marble", 8, SIZE, PPU).hammer((0.02, 0.1, -0.05), (1, 0.2, 0.1), depth=DEPTH / PPU, energy=1.0)
    assert not np.array_equal(faces[0].height, other[0].cut_face(0, broken()).height)
