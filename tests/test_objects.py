"""Objects cut more than once: the record, the saw and hammer tools, and faces that stay consistent."""
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from texsynth import cracks as crackmap
from texsynth.model import GenConfig, Generator
from texsynth.objects import (FLAT, HAMMER, SAW, Cut, FaceSource, Piece, break_depth_of, new_object)
from texsynth.slicing import HEIGHT_MAX, CutPlane, solid_cut_face
from texsynth.solid import SolidConfig, SolidGenerator

torch.manual_seed(0)
SOLID = SolidGenerator(SolidConfig(noise_ch=4, coarse=((4, 2),), widths=(8, 8, 8),
                                   dilations=((1, 2), (1,), (1,)))).eval()
PPU = 100.0
SIZE = (0.6, 0.4, 0.4)
DEPTH = 0.08


def block(seed=7):
    return new_object("marble", seed, SIZE, PPU, break_depth=DEPTH)


def source():
    return FaceSource.solid(SOLID, tile=32)


def random_points(n=6000, seed=0):
    return (np.random.default_rng(seed).random((n, 3)) - 0.5) * np.array(SIZE)


def four_pieces():
    """A hammer break, then a saw cut through one half and another break through the other."""
    below, above = block().hammer((0, 0, 0), (1, 0.2, 0.1))
    return [*below.saw((-0.1, 0, 0), (0, 0, 1)), *above.hammer((0.1, 0, 0), (0.3, 1, 0))]


def on_canvas(face, u0, v0, w, h):
    """The face's mask placed on a shared window of the plane's lattice."""
    canvas = np.zeros((h, w), bool)
    rows, cols = face.mask.shape
    canvas[face.v0 - v0:face.v0 - v0 + rows, face.u0 - u0:face.u0 - u0 + cols] = face.mask
    return canvas


# --- the record -----------------------------------------------------------------------------------------

def test_pieces_inherit_the_object_and_add_one_cut_each():
    whole = block()
    below, above = whole.hammer((0, 0, 0), (0, 0, 1))
    assert whole.sides == ()
    for piece, side in ((below, -1), (above, +1)):
        assert (piece.material, piece.seed, piece.size, piece.pixels_per_unit) == ("marble", 7, SIZE, PPU)
        assert len(piece.sides) == 1 and piece.sides[0][1] == side
    left, right = below.saw((0, 0, 0), (1, 0, 0))
    assert left.sides[0] == below.sides[0] and len(left.sides) == 2 and right.sides[1][1] == +1


def test_record_survives_json():
    for piece in [block(), *four_pieces()]:
        assert Piece.from_dict(json.loads(json.dumps(piece.to_dict()))) == piece


def test_the_same_cut_however_described():
    whole = block()
    first = whole.hammer((0.1, 0.0, 0.05), (1, 2, 3))
    second = whole.hammer((0.1, 0.3, -0.15), (-2, -4, -6))        # another point of the plane, normal reversed
    assert first == second


def test_tools():
    whole = block()
    sawn = whole.saw((0, 0, 0), (0, 1, 0))[0].sides[0][0]
    broken = whole.hammer((0, 0, 0), (0, 1, 0))[0].sides[0][0]
    deeper = whole.hammer((0, 0, 0), (0, 1, 0), depth=0.2)[0].sides[0][0]
    assert (sawn.tool, sawn.depth) == (SAW, 0.0)
    assert (broken.tool, broken.depth) == (HAMMER, DEPTH)          # the material's own break depth
    assert deeper.depth == 0.2 and sawn.plane == broken.plane
    plane = CutPlane.from_point_normal((0, 0, 0), (0, 1, 0), PPU)
    with pytest.raises(ValueError):
        Cut(plane, "laser")
    with pytest.raises(ValueError):
        Cut(plane, SAW, 0.1)
    with pytest.raises(ValueError):
        Cut(plane, HAMMER, -0.1)


def test_bad_cuts_are_refused():
    whole = block()
    with pytest.raises(ValueError):
        whole.saw((0, 0, 5.0), (0, 0, 1))                          # the plane misses the object
    below, above = whole.saw((0, 0, 0), (0, 0, 1))
    with pytest.raises(ValueError):
        below.saw((0, 0, 0.1), (0, 0, 1))                          # this plane lies in the other piece
    with pytest.raises(ValueError):
        below.hammer((0, 0, 0), (0, 0, 1))                         # the piece already ends there
    with pytest.raises(ValueError):
        whole.split(Cut(CutPlane.from_point_normal((0, 0, 0), (0, 0, 1), 2 * PPU), SAW))
    with pytest.raises(ValueError):
        new_object("marble", 1, (1, 0, 1), PPU)


def test_break_depth_comes_from_the_checkpoint():
    assert break_depth_of({"voxels_per_unit": 50.0}, 200.0) == 0.25
    assert break_depth_of({"voxels_per_unit": None, "normal_strength": 12.0}, 240.0) == 0.05
    assert break_depth_of({}, 300.0, default_px=30.0) == 0.1
    # Simulated breaks of stone are steeper than real ones, so stone keeps less of their depth.  Wood keeps it all.
    simulated = {"voxels_per_unit": 50.0, "relief": "fracture"}
    assert break_depth_of({**simulated, "texture": "pine"}, 200.0) == 0.25
    assert 0.1 < break_depth_of({**simulated, "texture": "marble"}, 200.0) < 0.2


# --- geometry -------------------------------------------------------------------------------------------

def test_corners_and_centre():
    whole = block()
    assert len(np.unique(whole.corners().round(9), axis=0)) == 8
    below, above = whole.saw((0.1, 0, 0), (1, 0, 0))
    assert np.allclose(below.centre(), (-0.1, 0, 0)) and np.allclose(above.centre(), (0.2, 0, 0))


def test_every_point_belongs_to_exactly_one_piece():
    points, faces = random_points(), source()
    count = sum(piece.inside(points, faces).astype(int) for piece in four_pieces())
    assert count.min() == 1 and count.max() == 1
    assert all(piece.inside(points, faces).sum() > 300 for piece in four_pieces())


def test_the_order_of_cuts_does_not_matter():
    whole, points, faces = block(), random_points(2000, 1), source()
    a = whole.hammer((0, 0, 0), (1, 0.2, 0.1))[0].hammer((0, 0.05, 0), (0.2, 1, 0))[1]
    b = whole.hammer((0, 0.05, 0), (0.2, 1, 0))[1].hammer((0, 0, 0), (1, 0.2, 0.1))[0]
    assert set(a.sides) == set(b.sides)
    assert np.array_equal(a.inside(points, faces), b.inside(points, faces))


def test_a_hammer_break_is_not_flat_and_a_saw_cut_is():
    points, faces = random_points(), source()
    broken = block().hammer((0, 0, 0), (0, 0, 1))[0]
    sawn = block().saw((0, 0, 0), (0, 0, 1))[0]
    assert np.array_equal(sawn.inside(points, faces), points[:, 2] < 0)
    moved = broken.inside(points, faces) != (points[:, 2] < 0)
    assert moved.any() and np.abs(points[moved, 2]).max() <= DEPTH / 2
    assert np.array_equal(broken.inside(points), points[:, 2] < 0)     # without a source: the flat plane


def test_inside_takes_one_point_or_a_grid():
    piece = block().saw((0, 0, 0), (0, 0, 1))[0]
    assert piece.inside((0.0, 0.0, -0.1)) and not piece.inside((0.0, 0.0, 0.1))
    grid = np.zeros((3, 5, 3))
    grid[..., 2] = -0.1
    assert piece.inside(grid).shape == (3, 5) and piece.inside(grid).all()


# --- faces ----------------------------------------------------------------------------------------------

def test_both_sides_of_a_cut_get_the_same_face():
    faces = source()
    below, above = block().hammer((0, 0, 0), (1, 0.2, 0.1))
    a, b = below.cut_face(0, faces), above.cut_face(0, faces)
    assert (a.u0, a.v0, a.side, b.side) == (b.u0, b.v0, -1, +1)
    assert np.array_equal(a.color, b.color) and np.array_equal(a.height, b.height)
    assert np.array_equal(a.mask, b.mask) and 0.3 < a.mask.mean() < 0.9
    # A source of its own reads the same face.
    c = above.cut_face(0, source())
    assert np.abs(a.color.astype(int) - c.color.astype(int)).max() <= 1
    assert np.abs(a.height.astype(int) - c.height.astype(int)).max() <= 16


def test_face_is_the_solid_on_the_plane():
    faces = source()
    face = block().hammer((0, 0, 0), (1, 0.2, 0.1))[0].cut_face(0, faces)
    rows, cols = face.mask.shape
    color, height = solid_cut_face(face.cut.plane, 7, face.u0, face.v0, cols, rows, SOLID, tile=32)
    assert np.abs(face.color.astype(int) - color.astype(int)).max() <= 1
    assert np.abs(face.height.astype(int) - height.astype(int)).max() <= 16


def test_saw_face_is_flat_and_keeps_the_color():
    faces = source()
    sawn = block().saw((0, 0, 0), (1, 0.2, 0.1))[0].cut_face(0, faces)
    broken = block().hammer((0, 0, 0), (1, 0.2, 0.1))[0].cut_face(0, faces)
    assert (sawn.height == FLAT).all() and broken.height.std() > 0
    assert set(map(tuple, sawn.normal_map().reshape(-1, 3))) == {(128, 128, 255)}
    assert len(np.unique(broken.normal_map().reshape(-1, 3), axis=0)) > 10
    # Same plane, so the same color where the two faces overlap; only the relief differs.
    du, dv = sawn.u0 - broken.u0, sawn.v0 - broken.v0
    rows, cols = sawn.mask.shape
    assert du >= 0 and dv >= 0
    assert np.array_equal(sawn.color, broken.color[dv:dv + rows, du:du + cols])
    both = sawn.mask & broken.mask[dv:dv + rows, du:du + cols]
    assert both.sum() > 0.8 * sawn.mask.sum()


def test_a_later_cut_splits_the_earlier_face_between_the_new_pieces():
    faces = source()
    below, _ = block().hammer((0, 0, 0), (1, 0.2, 0.1))
    left, right = below.hammer((0, 0.02, 0), (0.1, 1, 0.3))
    whole_face = below.cut_face(0, faces)
    window = (whole_face.u0 - 2, whole_face.v0 - 2, whole_face.mask.shape[1] + 4, whole_face.mask.shape[0] + 4)
    parts = [on_canvas(piece.cut_face(0, faces), *window) for piece in (left, right)]
    assert not (parts[0] & parts[1]).any()
    assert np.array_equal(parts[0] | parts[1], on_canvas(whole_face, *window))
    assert min(part.sum() for part in parts) > 100
    # The new cut's face is the same on both new pieces and stops at the earlier break.
    a, b = left.cut_face(1, faces), right.cut_face(1, faces)
    assert np.array_equal(a.mask, b.mask) and np.array_equal(a.height, b.height)
    uncut = block().hammer((0, 0.02, 0), (0.1, 1, 0.3))[0].cut_face(0, faces)
    assert 0.2 * uncut.mask.sum() < a.mask.sum() < 0.8 * uncut.mask.sum()


def test_face_points_lie_on_the_piece_and_on_its_neighbour():
    # Just inside either side of a masked face pixel is one piece or the other.
    faces = source()
    pieces = four_pieces()
    face = pieces[0].cut_face(0, faces)
    rows, cols = np.nonzero(face.mask)
    lift = (face.height[rows, cols].astype(np.float64) / HEIGHT_MAX - 0.5) * face.cut.depth
    surface = face.cut.plane.to_object(face.u0 + cols, face.v0 + rows, lift)
    step = 0.3 / PPU * face.cut.plane.normal
    assert pieces[0].inside(surface - step, faces).mean() > 0.95
    assert sum(piece.inside(surface + step, faces) for piece in pieces[2:]).mean() > 0.95


def test_piece_that_does_not_reach_a_cut_has_no_face_there():
    faces = source()
    _, above = block().saw((0, 0, 0), (0, 0, 1))
    near, far = above.saw((0, 0, 0.1), (0, 0, 1))
    assert near.cut_face(0, faces) is not None and far.cut_face(0, faces) is None
    assert set(near.faces(faces)) == {0, 1} and set(far.faces(faces)) == {1}


def test_mesh_matches_on_both_sides_and_faces_out_of_each_piece():
    faces = source()
    below, above = block().hammer((0, 0, 0), (1, 0.2, 0.1))
    va, _, fa = below.cut_face(0, faces).mesh(step=2)
    vb, uvb, fb = above.cut_face(0, faces).mesh(step=2)
    assert np.array_equal(va, vb) and np.array_equal(fa, fb[:, ::-1])
    assert fa.max() == len(va) - 1 and len(uvb) == len(vb)
    assert below.inside(va, faces, skip=0).all()                       # every vertex is on the piece's face
    normal = below.sides[0][0].plane.normal
    tri = va[fa]
    out = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) @ normal
    assert (out > 0).all()                                             # the lower piece's face looks up the normal
    assert np.abs((va @ normal)).max() <= DEPTH / 2 + 1e-9


def test_different_objects_break_differently():
    faces = source()
    a = block(1).hammer((0, 0, 0), (0, 0, 1))[0].cut_face(0, faces)
    b = block(2).hammer((0, 0, 0), (0, 0, 1))[0].cut_face(0, faces)
    assert not np.array_equal(a.height, b.height) and not np.array_equal(a.color, b.color)


def test_faces_from_a_2d_generator():
    torch.manual_seed(1)
    model = Generator(GenConfig(out_ch=4, n_textures=1, widths=(16, 12, 8))).eval()
    faces = FaceSource.planar(model)
    below, above = block().hammer((0, 0, 0), (0, 0, 1))
    a, b = below.cut_face(0, faces), above.cut_face(0, faces)
    assert np.array_equal(a.height, b.height) and a.height.std() > 0
    points = random_points(2000, 2)
    assert (below.inside(points, faces) ^ above.inside(points, faces)).all()


def test_source_reads_a_window_once_and_grows_it():
    calls = []

    def read(plane, seed, u0, v0, w, h):
        calls.append((u0, v0, w, h))
        uu, vv = np.meshgrid(np.arange(u0, u0 + w), np.arange(v0, v0 + h))
        return np.zeros((h, w, 3), np.uint8), (uu * 7 + vv * 13).astype(np.uint16)

    faces, plane = FaceSource(read), CutPlane.from_point_normal((0, 0, 0), (0, 0, 1), PPU)
    first = faces.window(plane, 1, 0, 0, 8, 8)[1]
    assert np.array_equal(faces.window(plane, 1, 2, 3, 4, 4)[1], first[3:7, 2:6]) and len(calls) == 1
    grown = faces.window(plane, 1, -4, 2, 6, 10)[1]
    assert calls[-1] == (-4, 0, 12, 12) and grown[0, 0] == (-4 * 7 + 2 * 13) % 65536
    faces.window(plane, 2, 0, 0, 8, 8)
    assert len(calls) == 3                                             # another object reads again
    # Between lattice points the relief is read bilinearly.
    cut = Cut(plane, HAMMER, 1.0)
    lift = faces.lift(cut, 1, np.array([1.5]), np.array([2.0]))
    assert np.isclose(lift[0], (1.5 * 7 + 2 * 13) / HEIGHT_MAX - 0.5)


# --- the outside: made once by the 2D texture model -----------------------------------------------------

from texsynth.slicing import cut_face

torch.manual_seed(2)
TEXTURES = Generator(GenConfig(out_ch=3, n_textures=2, widths=(16, 12, 8))).eval()
CODE = TEXTURES.embed.weight[1].detach().clone()


def skin():
    return FaceSource.planar(TEXTURES, code=CODE)


def test_outside_of_a_new_object_comes_from_the_texture_model():
    faces = block().outer_faces(skin())
    assert set(faces) == {(axis, sign) for axis in range(3) for sign in (-1, 1)}
    for (axis, sign), face in faces.items():
        rows, cols = face.mask.shape
        if axis == 0:
            color, _ = cut_face(face.cut.plane, 7, face.u0, face.v0, cols, rows, TEXTURES, code=CODE)
        else:                                                          # laid with the texture's horizontal along x
            assert abs(face.cut.plane.axes[1][0]) == 1
            turned, _ = cut_face(face.cut.plane, 7, face.v0, face.u0, rows, cols, TEXTURES, code=CODE)
            color = turned.transpose(1, 0, 2)
        assert np.array_equal(face.color, color)                       # the 2D model's region for this face
        assert face.cut.depth == 0 and (face.height == FLAT).all() and face.side == -sign
        other = [a for a in range(3) if a != axis]
        assert face.mask.sum() == np.prod([round(SIZE[a] * PPU) + 1 for a in other])
    assert not np.array_equal(faces[(0, 1)].color, faces[(0, -1)].color)      # every face has a texture of its own


def test_outside_changes_with_the_object_and_the_texture():
    a = block(1).outer_face(2, 1, skin())
    b = block(2).outer_face(2, 1, skin())
    c = block(1).outer_face(2, 1, FaceSource.planar(TEXTURES, code=TEXTURES.embed.weight[0].detach().clone()))
    assert not np.array_equal(a.color, b.color) and not np.array_equal(a.color, c.color)


def test_pieces_keep_their_part_of_the_outside():
    outside, inside = skin(), source()
    pieces = four_pieces()
    for key in [(0, 1), (1, -1), (2, 1)]:
        whole = block().outer_face(*key, outside)
        window = (whole.u0 - 2, whole.v0 - 2, whole.mask.shape[1] + 4, whole.mask.shape[0] + 4)
        parts = [piece.outer_face(*key, outside, inside) for piece in pieces]
        parts = [part for part in parts if part is not None]
        masks = [on_canvas(part, *window) for part in parts]
        assert sum(mask.astype(int) for mask in masks).max() == 1          # no pixel belongs to two pieces
        assert np.array_equal(np.any(masks, axis=0), on_canvas(whole, *window))
        for part in parts:                                                 # cutting does not repaint the outside
            rows, cols = np.nonzero(part.mask)
            assert np.array_equal(part.color[rows, cols],
                                  whole.color[rows + part.v0 - whole.v0, cols + part.u0 - whole.u0])


def test_outer_face_outline_follows_the_break():
    outside, inside = skin(), source()
    below, _ = block().hammer((0, 0, 0), (1, 0.2, 0.1))
    flat = below.outer_face(2, 1, outside)                                 # without the relief: a straight edge
    rough = below.outer_face(2, 1, outside, inside)
    assert flat.mask.shape == rough.mask.shape and not np.array_equal(flat.mask, rough.mask)
    assert abs(int(flat.mask.sum()) - int(rough.mask.sum())) < 0.2 * flat.mask.sum()


def test_piece_without_a_part_of_an_outer_face():
    below, above = block().saw((0, 0, 0), (1, 0, 0))
    assert below.outer_face(0, 1, skin()) is None and above.outer_face(0, 1, skin()) is not None
    assert set(below.outer_faces(skin())) == {(0, -1), (1, -1), (1, 1), (2, -1), (2, 1)}
    with pytest.raises(ValueError):
        below.outer_face(3, 1, skin())


def test_outer_mesh_lies_on_the_box_and_faces_outward():
    for (axis, sign), face in block().outer_faces(skin()).items():
        vertices, uvs, triangles = face.mesh(step=3)
        assert np.abs(vertices[:, axis] - sign * SIZE[axis] / 2).max() <= 0.5 / PPU
        tri = vertices[triangles]
        out = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, axis]
        assert (sign * out > 0).all() and len(uvs) == len(vertices)


# --- blows: cracks that leave one point ---------------------------------------------------------------

def test_a_blow_breaks_the_piece_around_the_point():
    whole, reads = block(), source()
    half = np.asarray(whole.size) / 2
    top = (0.05, 0.02, half[2])
    counts = [len(whole.strike(top, (0, 0, -1), energy, reads)) for energy in (0.5, 1.0, 1.5)]
    assert counts == [2, 3, 4]
    pieces = whole.strike(top, (0, 0, -1), 1.5, reads)
    for piece in pieces:
        for cut, _ in piece.sides:              # every crack passes through the point, along the blow
            distance = np.asarray(top) @ cut.plane.normal - cut.plane.offset_px / cut.plane.pixels_per_unit
            assert abs(distance) <= 1.0 / cut.plane.pixels_per_unit
            assert abs(cut.plane.normal[2]) < 0.02 and cut.strike[2] == 1.5
        near = np.linalg.norm(piece.corners() - np.asarray(top), axis=1).min()
        assert near <= 3.0 / whole.pixels_per_unit       # and every piece reaches it


def test_pieces_of_a_blow_fill_the_object_once():
    whole, reads = block(), source()
    pieces = whole.strike((0.05, 0.02, whole.size[2] / 2), (0, 0, -1), 1.5, reads)
    points = (np.random.default_rng(3).random((4000, 3)) - 0.5) * np.asarray(whole.size)
    assert np.all(sum(piece.inside(points, reads).astype(int) for piece in pieces) == 1)


def test_cracks_of_a_blow_leave_in_the_directions_asked():
    """Each later crack opens on the side of the first it was meant for, whichever way a plane keeps its normal."""
    whole = new_object("marble", 7, (2.0, 2.0, 2.0), PPU, break_depth=DEPTH)
    top, inward, across = np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])
    turned = np.cross(inward, across)
    arm = lambda degrees: np.cos(np.radians(degrees)) * across + np.sin(np.radians(degrees)) * turned

    def edges(pieces):                      # the angles round the blow at which one piece ends and the next begins
        owner = []
        for degrees in range(360):
            p = top + 0.08 * arm(degrees + 0.5) + 0.02 * inward
            owner.append([k for k, piece in enumerate(pieces) if all(n @ p <= limit for n, limit in piece._halfspaces())])
        assert all(len(o) == 1 for o in owner)
        return sorted((d + 1) % 360 for d in range(360) if owner[d] != owner[(d + 1) % 360])

    # 10 and 190 share the first plane; in two of these the plane's normal is kept the other way round.
    for arms in ([190.0, 10.0, 280.0], [10.0, 190.0, 280.0], [100.0, 280.0, 10.0], [200.0, 20.0, 110.0, 290.0, 65.0]):
        pieces = whole._along(top, arms, arm, None, 1.0)
        assert len(pieces) == len(arms) and edges(pieces) == sorted(arms)


def test_the_same_blow_gives_the_same_pieces_and_they_can_be_hit_again():
    whole = block()
    top = (0.05, 0.02, whole.size[2] / 2)
    first = whole.strike(top, (0, 0, -1), 1.5)
    assert first == whole.strike(top, (0, 0, -1), 1.5)
    assert first != replace(whole, seed=whole.seed + 1).strike(top, (0, 0, -1), 1.5)
    largest = max(first, key=lambda piece: np.ptp(piece.corners(), axis=0).prod())
    again = largest.strike(largest.centre(), (0, 0, -1), 1.0)
    assert len(again) == 3 and all(piece.sides[:len(largest.sides)] == largest.sides for piece in again)


def test_wood_splits_along_its_grain():
    pine = new_object("pine", 7, (0.7, 0.5, 0.5), 64, 0.1)
    below, above = pine.strike((0.05, 0.02, 0.25), (0, 0, -1), 2.0)
    assert abs(below.sides[0][0].plane.normal[0]) < 1e-6          # the crack holds the grain direction
    assert len(pine.strike((0.35, 0.02, 0.0), (-1, 0, 0), 2.0)) == 4      # hit on the end grain, it can star


def test_bad_blows_are_refused():
    with pytest.raises(ValueError):
        block().strike((0, 0, 0), (0, 0, -1), 0.0)
    with pytest.raises(ValueError):
        block().strike((5, 5, 5), (0, 0, -1))


class KnownCracks:
    """Stands in for the crack network: cracks at the given angles, and a note of what it was shown."""

    def __init__(self, *degrees):
        self.degrees, self.shown = degrees, None

    def handles(self, material):
        return True

    def softness(self, color, material):
        return 0.5 + 0.5 * color.mean(-1)

    def predict(self, x):
        self.shown = x
        return [np.full(20, d / 360 * crackmap.ANGLES) for d in self.degrees]


def test_the_crack_network_decides_the_number_and_the_directions():
    whole, reads = block(), source()
    top, down = np.array([0.05, 0.02, whole.size[2] / 2]), (0, 0, -1)
    assert whole.strike(top, down, 1.0, reads, cracks=KnownCracks()) == (whole,)
    assert whole.strike(top, down, 1.0, reads, cracks=KnownCracks(40)) == (whole,)        # one crack alone leaves it whole
    asked = KnownCracks(10, 100, 170, 290)
    pieces = whole.strike(top, down, 1.5, reads, cracks=asked)
    assert len(pieces) == 4
    points = (np.random.default_rng(3).random((4000, 3)) - 0.5) * np.asarray(whole.size)
    assert np.all(sum(piece.inside(points, reads).astype(int) for piece in pieces) == 1)
    # Angles are counted from the y axis towards the direction of the blow crossed with it.
    across, turned = np.array([0, 1.0, 0]), np.cross(down, [0, 1.0, 0])
    normals = {tuple(cut.plane.normal_q): cut.plane.normal for piece in pieces for cut, _ in piece.sides}.values()
    for degrees in (10, 170):                     # 100 and 290 are nearly opposite, so they share one plane
        way = np.cos(np.radians(degrees)) * across + np.sin(np.radians(degrees)) * turned
        assert min(abs(n @ way) for n in normals) < 0.02
    x = asked.shown
    assert x.shape == (crackmap.CHANNELS, crackmap.RINGS, crackmap.ANGLES) and np.isfinite(x).all()
    assert x[1][0].min() == 1.0 and x[1][-1].max() == 0.0             # the piece ends inside the map


def test_cracks_run_the_way_the_hammer_went():
    whole, reads = block(), source()
    top, down = np.array([0.05, 0.02, whole.size[2] / 2]), np.array([np.sin(0.6), 0.0, -np.cos(0.6)])
    asked = KnownCracks(10, 100, 190, 280)
    pieces = whole.strike(top, down, 1.5, reads, cracks=asked, skin=skin())
    assert len(pieces) == 4
    points = (np.random.default_rng(3).random((4000, 3)) - 0.5) * np.asarray(whole.size)
    assert np.all(sum(piece.inside(points, reads).astype(int) for piece in pieces) == 1)
    for piece in pieces:
        for cut, _ in piece.sides:                                    # every crack holds the line of the blow
            assert abs(cut.plane.normal @ down) < 0.01
            assert cut.strike[2] == 1.5                               # 34 degrees is no slip, so the blow keeps its energy
    # The section is the block as the hammer sees it, which is another outline than the face that is hit.
    straight = KnownCracks(10, 100, 190, 280)
    whole.strike(top, (0, 0, -1), 1.5, reads, cracks=straight, skin=skin())
    assert not np.allclose(asked.shown[1], straight.shown[1]) and np.isfinite(asked.shown).all()


def test_a_hammer_slips_on_a_flat_blow():
    whole, reads = block(), source()
    top, flat = (0.0, 0.0, whole.size[2] / 2), np.array([np.sin(1.3), 0.0, -np.cos(1.3)])
    pieces = whole.strike(top, flat, 1.5, reads, cracks=KnownCracks(0, 180))
    cut = pieces[0].sides[0][0]
    bite = np.array([np.sin(np.pi / 4), 0.0, -np.cos(np.pi / 4)])
    assert abs(cut.plane.normal @ bite) < 0.01 and np.isclose(cut.strike[2], 1.5 * np.cos(1.3) / np.cos(np.pi / 4))


def test_the_crack_network_sees_the_outside_and_the_grain():
    whole, reads = new_object("pine", 7, SIZE, PPU, DEPTH), source()
    top, down = (0.0, 0.0, SIZE[2] / 2), (0, 0, -1)
    bare, dressed = KnownCracks(0, 180), KnownCracks(0, 180)
    whole.strike(top, down, 1.0, reads, cracks=bare)
    whole.strike(top, down, 1.0, reads, cracks=dressed, skin=skin())
    assert not np.allclose(bare.shown[0], dressed.shown[0]) and np.allclose(bare.shown[1:], dressed.shown[1:])
    # Angles are counted from the direction of the fibres in wood.
    assert dressed.shown[4][0].argmax() in (0, crackmap.ANGLES // 2) and np.isclose(dressed.shown[4].max(), 1.0)
    with pytest.raises(ValueError):
        whole.strike(top, down, 1.0, cracks=bare)
