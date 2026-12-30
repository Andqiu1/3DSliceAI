"""Cut faces: both halves of a cut share one surface, however the plane is described."""
import numpy as np
import pytest
import torch

from texsynth.model import GenConfig, Generator
from texsynth.region import generate_region, generate_region_float
from texsynth.slicing import (HEIGHT_MAX, CutPlane, cap_mesh, cut_face, flip_faces,
                              fractal_height, model_height, ring_field, write_obj)

torch.manual_seed(0)
COLOR = Generator(GenConfig()).eval()                    # random weights: must hold for any weights
WITH_HEIGHT = Generator(GenConfig(out_ch=4)).eval()      # color plus displacement
PPU = 100.0
POINT = np.array([0.4, -1.2, 2.5])
NORMALS = [(0, 0, 1), (1, 0, 0), (0, -1, 0), (1, 2, 3), (-0.3, 0.1, -0.9)]


def other_description(plane, normal):
    """The same plane given by a different point and a flipped, rescaled normal."""
    u_axis, v_axis = plane.axes
    return CutPlane.from_point_normal(POINT + 3.0 * u_axis - 7.0 * v_axis,
                                      -2.5 * np.asarray(normal, float), PPU)


def face_normals(vertices, faces):
    p0, p1, p2 = (vertices[faces[:, k]] for k in range(3))
    return np.cross(p1 - p0, p2 - p0)


@pytest.mark.parametrize("normal", NORMALS)
def test_same_plane_however_described(normal):
    plane = CutPlane.from_point_normal(POINT, normal, PPU)
    assert other_description(plane, normal) == plane


@pytest.mark.parametrize("normal", NORMALS)
def test_axes_are_orthonormal_and_right_handed(normal):
    plane = CutPlane.from_point_normal(POINT, normal, PPU)
    u_axis, v_axis = plane.axes
    assert np.allclose([u_axis @ u_axis, v_axis @ v_axis, u_axis @ v_axis], [1, 1, 0], atol=1e-12)
    assert np.allclose(np.cross(u_axis, v_axis), plane.normal, atol=1e-12)


@pytest.mark.parametrize("normal", NORMALS)
def test_lattice_round_trip_and_points_lie_on_the_plane(normal):
    plane = CutPlane.from_point_normal(POINT, normal, PPU)
    u = np.array([-5, 0, 17, 10**6])
    v = np.array([3, -40, 0, -10**6])
    points = plane.to_object(u, v)
    back_u, back_v = plane.to_pixels(points)
    assert np.array_equal(back_u, u) and np.array_equal(back_v, v)
    assert np.allclose(points @ plane.normal * PPU, plane.offset_px, atol=1e-6)


def test_seed_changes_with_object_direction_and_depth():
    plane = CutPlane.from_point_normal((0, 0, 1.00), (0, 0, 1), PPU)
    deeper = CutPlane.from_point_normal((0, 0, 1.25), (0, 0, 1), PPU)
    tilted = CutPlane.from_point_normal((0, 0, 1.00), (0, 0.1, 1), PPU)
    seeds = {plane.seed(1), plane.seed(2), deeper.seed(1), tilted.seed(1)}
    assert len(seeds) == 4
    assert plane.seed(1) == CutPlane.from_point_normal((5, -3, 1.00), (0, 0, -4), PPU).seed(1)


@pytest.mark.parametrize("origin", [0, 10**6, -777_777, 2**40 + 3])
def test_relief_windows_agree_exactly(origin):
    a = fractal_height(7, origin + 3, origin - 5, 211, 157)
    b = fractal_height(7, origin + 90, origin + 41, 233, 190)
    overlap_a = a[46:, 87:]
    overlap_b = b[:157 - 46, :211 - 87]
    assert overlap_a.shape == overlap_b.shape and overlap_a.size > 0
    assert np.array_equal(overlap_a, overlap_b)
    assert a.dtype == np.uint16 and a.std() > 0


def test_stretch_elongates_relief_along_u():
    relief = fractal_height(3, 0, 0, 256, 256, stretch=(16, 1)).astype(np.float64)
    change_along_u = np.abs(np.diff(relief, axis=1)).mean()
    change_along_v = np.abs(np.diff(relief, axis=0)).mean()
    assert change_along_u * 4 < change_along_v


@pytest.mark.parametrize("normal", NORMALS)
def test_halves_interlock_exactly(normal):
    below_plane = CutPlane.from_point_normal(POINT, normal, PPU)
    above_plane = other_description(below_plane, normal)
    # Each half generates its own face, with a different tile size.
    color_a, height_a = cut_face(below_plane, 42, -30, 12, 96, 80, COLOR, tile=512)
    color_b, height_b = cut_face(above_plane, 42, -30, 12, 96, 80, COLOR, tile=48)
    assert np.array_equal(height_a, height_b)
    assert np.abs(color_a.astype(int) - color_b.astype(int)).max() <= 1

    vertices_a, _, faces_a = cap_mesh(below_plane, height_a, -30, 12, amplitude=0.05)
    vertices_b, _, faces_b = cap_mesh(above_plane, height_b, -30, 12, amplitude=0.05)
    faces_b = flip_faces(faces_b)
    assert np.array_equal(vertices_a, vertices_b)        # zero gap: the same points
    assert (face_normals(vertices_a, faces_a) @ below_plane.normal > 0).all()
    assert (face_normals(vertices_b, faces_b) @ below_plane.normal < 0).all()


def test_relief_is_centered_on_the_plane_and_bounded_by_amplitude():
    plane = CutPlane.from_point_normal(POINT, (1, 2, 3), PPU)
    height = fractal_height(plane.seed(9), 0, 0, 64, 64)
    vertices, uvs, faces = cap_mesh(plane, height, 0, 0, amplitude=0.2, step=4)
    distance = vertices @ plane.normal - plane.offset_px / PPU
    assert np.abs(distance).max() <= 0.1 + 1e-9
    assert vertices.shape == (16 * 16, 3) and uvs.shape == (16 * 16, 2)
    assert faces.shape == (15 * 15 * 2, 3)
    assert uvs.min() >= 0 and uvs.max() <= 1


def test_color_is_the_generator_region_for_the_plane_seed():
    plane = CutPlane.from_point_normal((0, 0, 1.5), (0, 0, 1), PPU)
    color, _ = cut_face(plane, 5, 100, -20, 64, 48, COLOR)
    assert np.array_equal(color, generate_region(COLOR, plane.seed(5), 100, -20, 64, 48))


def test_displacement_channel_drives_the_relief():
    plane = CutPlane.from_point_normal((0, 0, 1.5), (0, 0, 1), PPU)
    seed = plane.seed(5)
    color, height = cut_face(plane, 5, 0, 0, 96, 80, WITH_HEIGHT)
    assert color.shape == (80, 96, 3) and height.shape == (80, 96) and height.dtype == np.uint16
    expected = generate_region_float(WITH_HEIGHT, seed, 0, 0, 96, 80)[3].numpy().astype(np.float64)
    assert np.abs(height - expected * HEIGHT_MAX).max() <= 1.0
    tiled = model_height(WITH_HEIGHT, seed, 0, 0, 96, 80, tile=40)
    assert np.abs(height.astype(int) - tiled.astype(int)).max() <= 1


def test_parallel_cuts_expose_different_faces():
    near = CutPlane.from_point_normal((0, 0, 1.00), (0, 0, 1), PPU)
    far = CutPlane.from_point_normal((0, 0, 1.25), (0, 0, 1), PPU)
    color_near, height_near = cut_face(near, 1, 0, 0, 64, 64, COLOR)
    color_far, height_far = cut_face(far, 1, 0, 0, 64, 64, COLOR)
    assert not np.array_equal(height_near, height_far)
    assert not np.array_equal(color_near, color_far)


def test_rings_are_circles_around_the_pith_on_an_end_cut():
    plane = CutPlane.from_point_normal((0, 0, 0.3), (0, 0, 1), PPU)
    rings = ring_field(plane, 1, -50, -50, 101, 101, ring_width=0.05, wobble=0.0)
    points = plane.to_object(*np.meshgrid(np.arange(-50, 51), np.arange(-50, 51)))
    assert np.allclose(rings, np.hypot(points[..., 0], points[..., 1]) / 0.05, atol=1e-4)
    assert rings[50, 50] == 0 and np.isclose(rings[50, 100], 10.0)


def test_rings_run_straight_along_the_trunk_without_wobble():
    plane = CutPlane.from_point_normal((0.2, 0, 0), (1, 0, 0), PPU)      # a cut along the trunk
    rings = ring_field(plane, 1, -40, -40, 80, 80, wobble=0.0)
    u_axis, _ = plane.axes
    along_axis = 1 if abs(u_axis[2]) > 0.5 else 0                        # array axis that follows the trunk
    assert np.abs(np.diff(rings, axis=along_axis)).max() < 1e-5
    assert np.abs(np.diff(rings, axis=1 - along_axis)).max() > 1e-3


def test_rings_continue_from_one_face_to_another():
    first = CutPlane.from_point_normal((0.1, 0.2, 0.3), (0, 0, 1), PPU)
    rings_first = ring_field(first, 4, 0, 0, 64, 64)
    for u, v in [(5, 9), (40, 22), (63, 63)]:
        point = first.to_object(u, v)
        second = CutPlane.from_point_normal(point, (1, 0.4, 0.2), PPU)   # another cut through the same point
        su, sv = second.to_pixels(point)
        value = ring_field(second, 4, int(su), int(sv), 1, 1)[0, 0]
        assert abs(value - rings_first[v, u]) < 0.3                      # within the pixel rounding


def test_ring_windows_agree_exactly():
    plane = CutPlane.from_point_normal(POINT, (1, 2, 3), PPU)
    a = ring_field(plane, 4, 10**6, -20, 90, 70)
    b = ring_field(plane, 4, 10**6 + 30, 5, 80, 60)
    assert np.array_equal(a[25:, 30:], b[:45, :60])
    assert ring_field(plane, 5, 10**6, -20, 90, 70).tolist() != a.tolist()


def test_write_obj(tmp_path):
    plane = CutPlane.from_point_normal(POINT, (0, 0, 1), PPU)
    vertices, uvs, faces = cap_mesh(plane, fractal_height(1, 0, 0, 5, 4), 0, 0, amplitude=0.1)
    path = tmp_path / "cap.obj"
    write_obj(path, vertices, uvs, faces)
    lines = path.read_text().splitlines()
    assert sum(line.startswith("v ") for line in lines) == 20
    assert sum(line.startswith("vt ") for line in lines) == 20
    assert sum(line.startswith("f ") for line in lines) == 24
    assert lines[-1].startswith("f ") and "/" in lines[-1]


# --- faces read from a 3D solid texture ------------------------------------------------------------------

from texsynth.slicing import solid_cut_face
from texsynth.solid import SolidConfig, SolidGenerator, solid_block

SOLID = SolidGenerator(SolidConfig(noise_ch=4, coarse=((4, 2),), widths=(8, 8, 8),
                                   dilations=((1, 2), (1,), (1,)))).eval()


@pytest.mark.parametrize("normal", NORMALS)
def test_solid_face_is_the_same_for_both_halves(normal):
    plane = CutPlane.from_point_normal(POINT, normal, PPU)
    color, height = solid_cut_face(plane, 7, -20, -12, 40, 28, SOLID)
    color_other, height_other = solid_cut_face(other_description(plane, normal), 7, -20, -12, 40, 28, SOLID, tile=16)
    assert color.shape == (28, 40, 3) and color.dtype == np.uint8
    assert height.shape == (28, 40) and height.dtype == np.uint16
    assert np.abs(color.astype(int) - color_other.astype(int)).max() <= 1          # float rounding only
    assert np.abs(height.astype(int) - height_other.astype(int)).max() <= 16


def test_solid_face_on_an_axis_plane_is_a_slice_of_the_solid():
    # A cut normal to z at depth 250 px shows the voxels of the object's solid at z = 250.
    plane = CutPlane.from_point_normal((0, 0, 2.5), (0, 0, 1), PPU)
    color, height = solid_cut_face(plane, 7, -8, -6, 16, 12, SOLID)
    u_axis, v_axis = plane.axes
    corner = plane.offset_px * plane.normal - 8 * u_axis - 6 * v_axis
    assert np.allclose(np.abs(u_axis) + np.abs(v_axis), [1, 1, 0]) and corner[2] == 250
    span = lambda axis: int(round(min(corner[axis], (corner + 15 * u_axis + 11 * v_axis)[axis])))
    block_color, block_height = solid_block(SOLID, 7, span(0), span(1), 250, 16, 16, 1)
    at = np.rint(plane.to_object(*np.meshgrid(np.arange(-8, 8), np.arange(-6, 6))) * PPU).astype(int)
    rows, cols = at[..., 1] - span(1), at[..., 0] - span(0)
    assert np.array_equal(color, block_color[0, rows, cols]) and np.array_equal(height, block_height[0, rows, cols])


def test_two_cuts_of_one_object_agree_where_they_cross():
    # Unlike cut_face, the solid gives crossing planes the same values along their shared line.
    first = CutPlane.from_point_normal((0, 0, 0), (0, 0, 1), PPU)
    second = CutPlane.from_point_normal((0, 0, 0), (0, 1, 0), PPU)
    a, _ = solid_cut_face(first, 3, -30, -30, 60, 60, SOLID)
    b, _ = solid_cut_face(second, 3, -30, -30, 60, 60, SOLID)
    line_a = {tuple(first.to_object(u, v).round(6)): tuple(a[v + 30, u + 30])
              for u in range(-30, 30) for v in range(-30, 30) if abs(first.to_object(u, v)[1]) < 1e-9}
    line_b = {tuple(second.to_object(u, v).round(6)): tuple(b[v + 30, u + 30])
              for u in range(-30, 30) for v in range(-30, 30) if abs(second.to_object(u, v)[2]) < 1e-9}
    shared = set(line_a) & set(line_b)
    assert len(shared) >= 50
    assert all(max(abs(int(p) - int(q)) for p, q in zip(line_a[k], line_b[k])) <= 1 for k in shared)


def test_different_objects_have_different_solids():
    plane = CutPlane.from_point_normal(POINT, (1, 2, 3), PPU)
    assert not np.array_equal(solid_cut_face(plane, 1, 0, 0, 24, 24, SOLID)[0],
                              solid_cut_face(plane, 2, 0, 0, 24, 24, SOLID)[0])


def test_fracture_mixes_noise_into_a_learned_relief_and_halves_still_agree():
    plane = CutPlane.from_point_normal(POINT, (1, 2, 3), PPU)
    _, learned = cut_face(plane, 5, -16, -16, 48, 40, WITH_HEIGHT)
    _, noise = cut_face(plane, 5, -16, -16, 48, 40, WITH_HEIGHT, fracture=1.0)
    _, half = cut_face(plane, 5, -16, -16, 48, 40, WITH_HEIGHT, fracture=0.5)
    assert np.array_equal(noise, fractal_height(plane.seed(5), -16, -16, 48, 40))
    assert np.abs(half.astype(int) - (learned.astype(int) + noise.astype(int)) / 2).max() <= 1
    _, other = cut_face(other_description(plane, (1, 2, 3)), 5, -16, -16, 48, 40, WITH_HEIGHT, fracture=0.5)
    assert np.abs(half.astype(int) - other.astype(int)).max() <= 1
    with pytest.raises(ValueError):
        cut_face(plane, 5, 0, 0, 8, 8, WITH_HEIGHT, fracture=1.5)
