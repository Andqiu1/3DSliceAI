"""The outside of a box as one surface: gutters that carry the pattern across edges and corners.

A flat texture cannot go round the corner of a cube: three 90 degree faces
leave 90 degrees of curvature at the vertex, and an atlas has to cut along
some edges (docs/marble-splits-and-cube-corners.md).  A solid texture has no
such problem.  When the outside of an object is read from the solid
(``FaceSource.solid``), the faces that meet on an edge own the same voxels
along it and the three faces at a corner own the same voxel, so the colors
agree exactly there.

What an atlas still needs is padding.  Filtering and mip-mapping read a few
pixels past the edge of a face, and there they find whatever the atlas holds
next to it.  ``padded_outer_faces`` fills that gutter with what the
neighboring face shows past the edge, unfolded flat: stepping ``k`` pixels
off one face lands ``k`` pixels in from the edge on the next.  The diagonal
pixels beyond a corner have no neighbor (that is the missing 90 degrees) and
are filled from the neighbor across the first edge they pass.
"""

from __future__ import annotations

import numpy as np

from .objects import FaceSource, Piece


def _read(face, points: np.ndarray) -> np.ndarray:
    """Colors of an outer face at voxel points (..., 3) on its plane."""
    ua, va = face.cut.plane.axes
    u = np.rint(points @ ua).astype(np.int64) - face.u0
    v = np.rint(points @ va).astype(np.int64) - face.v0
    return face.color[v, u]


def padded_outer_faces(piece: Piece, skin: FaceSource, pad: int = 4) -> dict[tuple[int, int], tuple[np.ndarray, int, int]]:
    """The six outer faces of an uncut box, each with ``pad`` pixels of its neighbors' pattern all round.

    Returns ``{(axis, sign): (color, u0, v0)}``.  ``color`` is uint8
    (h + 2 pad, w + 2 pad, 3) and covers the lattice window of the face's
    plane that starts at (u0, v0): the face itself is the middle ``h x w``,
    exactly what ``Piece.outer_face`` reads there, and the border is the
    gutter.  ``skin`` must be a solid (``FaceSource.solid``): a 2D texture
    has no pattern to continue across an edge.
    """
    if piece.sides:
        raise ValueError("padding is defined for the box of an uncut object")
    if not skin.volumetric:
        raise ValueError("the faces of a box continue into each other only when the skin is a solid texture")
    if pad < 0:
        raise ValueError("pad cannot be negative")
    n = np.array(piece.half_px)
    faces = piece.outer_faces(skin)
    padded = {}
    for (axis, sign), face in faces.items():
        plane = face.cut.plane
        ua, va = plane.axes
        rows, cols = np.nonzero(face.mask)
        us = np.arange(face.u0 + cols.min() - pad, face.u0 + cols.max() + 1 + pad)
        vs = np.arange(face.v0 + rows.min() - pad, face.v0 + rows.max() + 1 + pad)
        uu, vv = np.meshgrid(us, vs)
        points = np.rint(plane.offset_px * plane.normal + uu[..., None] * ua + vv[..., None] * va).astype(np.int64)
        beyond = np.maximum(np.abs(points) - n, 0)                           # how far past each side of the box
        color = np.empty(points.shape, np.uint8)
        own = ~(beyond > 0).any(-1)
        color[own] = _read(face, points[own])
        undone = ~own
        for edge in (a for a in range(3) if a != axis):                      # the first edge a pixel passes
            for side in (-1, 1):
                here = undone & (beyond[..., edge] > 0) & (np.sign(points[..., edge]) == side)
                if not here.any():
                    continue
                onto = points[here].copy()
                k = beyond[here][:, edge]
                onto[:, edge] = side * n[edge]                               # the edge itself, on the next face
                onto[:, axis] = sign * np.maximum(n[axis] - k, -n[axis])     # k pixels in from it, down that face
                other = 3 - axis - edge
                onto[:, other] = np.clip(onto[:, other], -n[other], n[other])   # past a corner: hold at the edge
                color[here] = _read(faces[(edge, side)], onto)
                undone &= ~here
        padded[(axis, sign)] = (color, int(us[0]), int(vs[0]))
    return padded
