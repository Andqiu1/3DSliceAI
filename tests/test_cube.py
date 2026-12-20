"""The outside of a box read from the solid: no mismatch on edges or corners, and the veins continue onto cuts."""
from itertools import product

import numpy as np
import pytest
import torch

from texsynth.cube import padded_outer_faces
from texsynth.objects import FaceSource, new_object
from texsynth.solid import SolidConfig, SolidGenerator, solid_block

torch.manual_seed(0)
SOLID = SolidGenerator(SolidConfig(noise_ch=4, coarse=((4, 2),), widths=(8, 8, 8),
                                   dilations=((1, 2), (1,), (1,)))).eval()
PPU = 50.0
SIZES = [(0.6, 0.4, 0.5), (0.607, 0.403, 0.5), (0.624, 0.424, 0.5), (0.5, 0.5, 0.5)]    # the 2nd and 3rd are not whole pixels: one rounds down, one up


def box(size=SIZES[0], seed=7):
    return new_object("marble", seed, size, PPU)


def skin():
    return FaceSource.solid(SOLID, tile=32)


def at(face, points):
    """Color of an outer face at voxel points (..., 3) on its plane."""
    ua, va = face.cut.plane.axes
    u = np.rint(points @ ua).astype(int) - face.u0
    v = np.rint(points @ va).astype(int) - face.v0
    assert face.mask[v, u].all()                               # the voxel belongs to the face
    return face.color[v, u]


def edge_voxels(piece, axis_a, sign_a, axis_b, sign_b):
    """Voxels along the edge where face (axis_a, sign_a) meets face (axis_b, sign_b)."""
    n = piece.half_px
    c = 3 - axis_a - axis_b
    points = np.zeros((2 * n[c] + 1, 3))
    points[:, axis_a], points[:, axis_b] = sign_a * n[axis_a], sign_b * n[axis_b]
    points[:, c] = np.arange(-n[c], n[c] + 1)
    return points


@pytest.mark.parametrize("size", SIZES)
def test_outer_face_is_the_solid_on_the_box(size):
    piece = box(size)
    n = piece.half_px
    block, _ = solid_block(SOLID, 7, -n[0], -n[1], -n[2], 2 * n[0] + 1, 2 * n[1] + 1, 2 * n[2] + 1, tile=32)
    for (axis, sign), face in piece.outer_faces(skin()).items():
        rows, cols = np.nonzero(face.mask)
        ua, va = face.cut.plane.axes
        p = np.rint(face.cut.plane.offset_px * face.cut.plane.normal
                    + (face.u0 + cols)[:, None] * ua + (face.v0 + rows)[:, None] * va).astype(int)
        assert (p[:, axis] == sign * n[axis]).all()
        assert np.array_equal(face.color[rows, cols], block[p[:, 2] + n[2], p[:, 1] + n[1], p[:, 0] + n[0]])


@pytest.mark.parametrize("size", SIZES)
def test_faces_agree_along_all_12_edges(size):
    piece = box(size)
    faces = piece.outer_faces(skin())
    count = 0
    for (a, sa), (b, sb) in product(faces, faces):
        if a < b:
            points = edge_voxels(piece, a, sa, b, sb)
            assert np.array_equal(at(faces[a, sa], points), at(faces[b, sb], points))
            count += 1
    assert count == 12


@pytest.mark.parametrize("size", SIZES)
def test_three_faces_read_the_same_voxel_at_all_8_corners(size):
    piece = box(size)
    faces = piece.outer_faces(skin())
    n = np.array(piece.half_px)
    for signs in product((-1, 1), repeat=3):
        corner = np.array(signs) * n
        found = [at(faces[axis, signs[axis]], corner[None])[0] for axis in range(3)]
        assert np.array_equal(found[0], found[1]) and np.array_equal(found[0], found[2])


def test_box_sides_are_whole_pixels_and_meshes_meet_on_the_edge():
    piece = box(SIZES[1])
    assert piece.half_px == (15, 10, 12)
    assert np.allclose(piece.half * PPU, np.rint(piece.half * PPU))
    faces = piece.outer_faces(skin())
    for (a, sa), (b, sb) in [((0, 1), (1, 1)), ((1, -1), (2, 1)), ((0, -1), (2, -1))]:
        va, vb = faces[a, sa].mesh()[0], faces[b, sb].mesh()[0]
        shared = {tuple(np.round(p, 9)) for p in va} & {tuple(np.round(p, 9)) for p in vb}
        assert len(shared) == 2 * piece.half_px[3 - a - b] + 1       # one vertex per voxel along the edge, in both


def test_veins_continue_from_the_outside_onto_a_cut():
    piece = box()
    outside, inside = skin(), skin()
    below, above = piece.saw((0.1, 0, 0), (1, 0, 0))
    cut = above.faces(inside)[0]
    faces = above.outer_faces(outside, inside)
    n = piece.half_px
    x = int(round(0.1 * PPU))
    for axis in (1, 2):                                             # the line where the cut meets +y, -y, +z, -z
        for sign in (-1, 1):
            c = 3 - axis
            points = np.zeros((2 * n[c] + 1, 3))
            points[:, 0], points[:, axis] = x, sign * n[axis]
            points[:, c] = np.arange(-n[c], n[c] + 1)
            u_axis, v_axis = cut.cut.plane.axes
            u = np.rint(points @ u_axis).astype(int) - cut.u0
            v = np.rint(points @ v_axis).astype(int) - cut.v0
            assert np.array_equal(cut.color[v, u], at(faces[axis, sign], points))


@pytest.mark.parametrize("size", SIZES[:3])
def test_gutters_continue_the_pattern_across_every_edge(size):
    piece = box(size)
    pad = 4
    padded = padded_outer_faces(piece, skin(), pad)
    faces = piece.outer_faces(skin())
    n = np.array(piece.half_px)
    for (axis, sign), (color, u0, v0) in padded.items():
        face = faces[axis, sign]
        rows, cols = np.nonzero(face.mask)
        inner = color[pad:-pad, pad:-pad]                           # the face itself is untouched
        assert np.array_equal(inner, face.color[rows.min():rows.max() + 1, cols.min():cols.max() + 1])
        ua, va = face.cut.plane.axes
        uu, vv = np.meshgrid(np.arange(u0, u0 + color.shape[1]), np.arange(v0, v0 + color.shape[0]))
        points = np.rint(face.cut.plane.offset_px * face.cut.plane.normal
                         + uu[..., None] * ua + vv[..., None] * va).astype(int)
        beyond = np.maximum(np.abs(points) - n, 0)
        one_edge = ((beyond > 0).sum(-1) == 1)                      # not the diagonal pixels past a corner
        for index in zip(*np.nonzero(one_edge)):
            p, k = points[index], beyond[index]
            edge = int(np.argmax(k))
            onto = p.copy()                                         # unfold: k pixels off this face = k pixels in on the next
            onto[edge], onto[axis] = np.sign(p[edge]) * n[edge], sign * (n[axis] - k[edge])
            assert np.array_equal(color[index], at(faces[edge, int(np.sign(p[edge]))], onto[None])[0])
        assert one_edge.sum() > 0


def test_gutter_at_a_corner_comes_from_a_neighbor_not_from_nowhere():
    piece = box()
    padded = padded_outer_faces(piece, skin(), 3)
    faces = piece.outer_faces(skin())
    for key, (color, u0, v0) in padded.items():
        for corner in (color[:3, :3], color[:3, -3:], color[-3:, :3], color[-3:, -3:]):
            assert corner.std() > 0                                 # filled with the pattern, not left blank


def test_padding_needs_a_solid_and_an_uncut_box():
    with pytest.raises(ValueError):
        padded_outer_faces(box().saw((0, 0, 0), (1, 0, 0))[0], skin())
    with pytest.raises(ValueError):
        padded_outer_faces(box(), FaceSource(lambda *a: None))


def test_outside_is_deterministic_and_changes_with_the_seed():
    a = box(seed=2**40 + 3).outer_face(2, 1, skin())
    b = box(seed=2**40 + 3).outer_face(2, 1, skin())
    c = box(seed=2**40 + 4).outer_face(2, 1, skin())
    assert np.array_equal(a.color, b.color) and not np.array_equal(a.color, c.color)
