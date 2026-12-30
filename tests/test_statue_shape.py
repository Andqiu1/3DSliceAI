"""The statue's voxel shape (scripts/art/make_statue_shape.py): what counts as inside, and how deep."""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "art"))
import make_statue_shape as statue  # noqa: E402


def box_mesh(low, high):
    """A closed box as 12 triangles."""
    (x0, y0, z0), (x1, y1, z1) = low, high
    points = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], np.float64)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    corners = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))], np.int64)
    return points, corners


def test_a_box_fills_its_voxels_and_no_others():
    points, corners = box_mesh((4, 6, 5), (14, 12, 20))
    inside = statue.occupancy(points, corners, (20, 18, 26))
    want = np.zeros((20, 18, 26), bool)
    want[4:14, 6:12, 5:20] = True
    assert np.array_equal(inside, want)


def test_a_hole_in_the_mesh_does_not_leak():
    # One triangle missing: lines along one axis through the gap count wrongly; the other two axes outvote them.
    points, corners = box_mesh((4, 6, 5), (14, 12, 20))
    inside = statue.occupancy(points, corners[1:], (20, 18, 26))
    want = np.zeros((20, 18, 26), bool)
    want[4:14, 6:12, 5:20] = True
    assert np.array_equal(inside, want)


def test_depth_is_a_distance_with_the_sign_of_inside():
    inside = np.zeros((40, 40, 40), bool)
    inside[10:30, 10:30, 10:30] = True
    depth = statue.signed_distance(inside)
    # The smoothing rounds the corners by less than a voxel, so the sign is checked a voxel away from the surface.
    outside = np.ones_like(inside)
    outside[9:31, 9:31, 9:31] = False
    assert (depth[11:29, 11:29, 11:29] > 0).all() and (depth[outside] < 0).all()
    assert depth[20, 20, 10] > 0 > depth[20, 20, 9]   # and at the surface itself in the middle of a face
    assert abs(depth[20, 20, 12] - 2.5) < 0.35      # the middle of the third voxel in from a face
    assert abs(depth[20, 20, 7] + 2.5) < 0.35       # and of the third voxel out
    assert depth[20, 20, 20] >= statue.REACH and depth[1, 1, 1] <= -statue.REACH


def test_the_floor_of_the_grid_is_not_a_surface():
    # A shape standing on the grid's floor is as deep there as the stone beside it says: the block closes it.
    inside = np.zeros((30, 20, 30), bool)
    inside[8:22, 0:12, 8:22] = True
    depth = statue.signed_distance(inside)
    assert depth[15, 0, 15] > 5.0


def test_the_file_is_laid_out_as_the_block_is(tmp_path):
    depth = np.full((3, 4, 5), -2.0, np.float32)
    depth[2, 3, 1] = 3.0                              # x 2, the top row, z 1
    path = tmp_path / "statue.shape"
    unit = statue.write_shape(path, depth)
    raw = path.read_bytes()
    assert raw[:4] == b"SSH1"
    nx, ny, nz, stored = struct.unpack("<iiif", raw[4:20])
    assert (nx, ny, nz) == (3, 4, 5) and abs(stored - unit) < 1e-7
    counts = np.frombuffer(raw[20:], np.int8).reshape(nz, ny, nx)
    assert counts[1, 0, 2] == round(3.0 / unit) and (counts < 0).sum() == counts.size - 1
