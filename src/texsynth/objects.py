"""Objects that can be cut more than once.

An object is a box of one material with a seed, in a frame of its own that
never moves.  Its outside (``Piece.outer_face``) is read from the 3D solid
texture, so that it continues into every cut, or, if the caller prefers, from
the 2D texture model.  Cutting it gives two pieces, and the faces a cut
exposes come from the split model, the 3D solid (``Piece.cut_face``).  A piece is the same record plus
the cuts that bound it and the side of each it lies on, so a piece can be cut
again and every piece keeps reading the material in the original frame.
Nothing else is stored: the color and relief of every face are recomputed
from the record whenever they are needed, and they come out the same each
time.

A cut is made with a tool.  A saw leaves a flat face.  A hammer leaves the
learned break relief at the depth the material breaks with.  Both use the
same plane bookkeeping, so the two sides of any cut share one surface and fit
back together, and a later cut ends exactly where an earlier one passes.

A hammer cut can also record the strike: where the blow landed and with how
much energy.  For such a cut the fracture network (``texsynth.fracnet``)
predicts the break from the colors of the struck face and the strike, and
that surface replaces the generic relief (``FaceSource.broken``).

A cut follows a plane the caller chooses.  A blow does not need one:
``Piece.strike`` takes the point that is hit, and cracks run out from that
point, so the piece comes apart into pieces that meet there.  The crack
network (``texsynth.cracks``) decides how many cracks there are and which way
they go.  Without that network a simple rule takes the directions in which
the material is darkest.  Each crack is a hammer cut through the point, so
everything above holds for it.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np

from . import cracks as crackmap
from .normals import flip_normals, normal_map_uint8
from .slicing import HEIGHT_MAX, CutPlane, cap_mesh, cut_face, flip_faces, solid_cut_face

SAW, HAMMER = "saw", "hammer"
TOOLS = (SAW, HAMMER)
FLAT = (HEIGHT_MAX + 1) // 2      # height written for a saw cut; its depth is 0, so the face is flat whatever is stored
STRIKE_MARGIN = 24                # pixels of material around a struck face that the fracture network also sees
GRAIN = {"pine": (1.0, 0.0, 0.0)}  # direction a material splits along, in the object's frame
LEARNED_RELIEF = 0.6              # share of a stone's learned relief that is kept, so that it is as steep as real stone
ARM_STEP = 15                     # degrees between the directions a crack can leave the blow in
ARM_GAP = 45                      # no two cracks leave it closer together than this


@dataclass(frozen=True)
class Cut:
    """One cut: the plane, the tool, and the full depth of the relief in object units.

    A hammer cut may also record the strike that made it.  ``strike`` is
    (u, v, energy): where the blow landed on the plane, in lattice pixels,
    and its energy, with 1 an ordinary blow.  ``region`` is the lattice
    window (u0, v0, w, h) of the face that was struck, with a margin.  The
    break of a struck cut is computed once over that window, so every piece
    the cut bounds reads the same surface.
    """

    plane: CutPlane
    tool: str = HAMMER
    depth: float = 0.0
    strike: tuple[float, float, float] | None = None
    region: tuple[int, int, int, int] | None = None

    def __post_init__(self):
        if self.tool not in TOOLS:
            raise ValueError(f"tool must be one of {TOOLS}, not {self.tool!r}")
        if self.depth < 0:
            raise ValueError("depth cannot be negative")
        if self.tool == SAW and self.depth != 0:
            raise ValueError("a saw cut is flat: its depth is 0")
        if (self.strike is None) != (self.region is None):
            raise ValueError("a strike is recorded together with the region it broke")
        if self.strike is not None:
            if self.tool != HAMMER:
                raise ValueError("only a hammer cut records a strike")
            if len(self.strike) != 3 or not self.strike[2] > 0:
                raise ValueError("a strike is (u, v, energy) with a positive energy")
            if len(self.region) != 4 or self.region[2] <= 0 or self.region[3] <= 0:
                raise ValueError("a region is (u0, v0, w, h) with a positive size")

    def to_dict(self) -> dict:
        d = {"normal_q": list(self.plane.normal_q), "offset_px": self.plane.offset_px,
             "tool": self.tool, "depth": self.depth}
        if self.strike is not None:
            d["strike"] = {"u": self.strike[0], "v": self.strike[1], "energy": self.strike[2],
                           "region": list(self.region)}
        return d

    @classmethod
    def from_dict(cls, d: dict, pixels_per_unit: float) -> "Cut":
        plane = CutPlane(tuple(int(c) for c in d["normal_q"]), int(d["offset_px"]), float(pixels_per_unit))
        blow = d.get("strike")
        if blow is None:
            return cls(plane, d["tool"], float(d["depth"]))
        return cls(plane, d["tool"], float(d["depth"]), (float(blow["u"]), float(blow["v"]), float(blow["energy"])),
                   tuple(int(c) for c in blow["region"]))


class FaceSource:
    """Reads the color and relief of cut planes from a model, and keeps what it has read.

    ``read(plane, object_seed, u0, v0, w, h)`` returns ``(color, height)`` as
    uint8 (h, w, 3) and uint16 (h, w) for a window of the plane's lattice.
    Later requests inside a window already read cost nothing.
    """

    def __init__(self, read, surface=None, volumetric: bool = False):
        self._read = read
        # True when the color is a function of the 3D position alone (a solid texture), so a plane may be read
        # in any orientation and faces that meet on an edge or a corner read the same voxels there.
        self.volumetric = volumetric
        self._kept = {}
        self._surface = surface           # for struck cuts: (cut, seed) -> the height over the cut's region
        self._breaks = {}

    @classmethod
    def solid(cls, model, device: str = "cpu", tile: int = 96) -> "FaceSource":
        """Faces read from a 3D solid texture: every face of an object shows the same field."""
        return cls(lambda plane, seed, u0, v0, w, h: solid_cut_face(plane, seed, u0, v0, w, h, model,
                                                                    tile=tile, device=device), volumetric=True)

    @classmethod
    def planar(cls, color_model, height_model=None, code=None, device: str = "cpu", tile: int = 512) -> "FaceSource":
        """Faces from a 2D generator: each plane gets a texture of its own, seeded by the object and the plane."""
        return cls(lambda plane, seed, u0, v0, w, h: cut_face(plane, seed, u0, v0, w, h, color_model,
                                                              height_model=height_model, tile=tile,
                                                              device=device, code=code))

    @classmethod
    def broken(cls, base: "FaceSource", fracture, material: str) -> "FaceSource":
        """Faces whose breaks are predicted by the fracture network.

        Color is read from ``base``.  For a hammer cut that records a strike,
        the height is what ``fracture`` (a ``texsynth.fracnet.Fracture``)
        predicts: it builds the toughness of the slab around the struck face
        from the face's own colors, hashed grains and the strike, and the
        network turns that into the break.  The break is scaled to the depth
        of the cut.  ``fracnet.RELIEF * fracture.depth`` pixels make it as
        steep as real stone.  Cuts without a strike keep the relief of ``base``.
        """
        if not fracture.handles(material):
            raise ValueError(f"the fracture network has no toughness recipe for {material!r}")

        def surface(cut: Cut, seed: int) -> np.ndarray:
            u0, v0, w, h = cut.region
            color, _ = base.window(cut.plane, seed, u0, v0, w, h)
            grains = zlib.crc32(repr((int(seed), cut.plane.normal_q, cut.plane.offset_px)).encode())
            above = fracture.predict(fracture.slab(color, material, grains, u0, v0, [cut.strike])).cpu().numpy()
            return np.clip(np.rint((above / fracture.depth + 0.5) * HEIGHT_MAX), 0, HEIGHT_MAX).astype(np.uint16)

        return cls(base.window, surface, volumetric=base.volumetric)

    def _struck(self, cut: Cut, seed: int, u0: int, v0: int, w: int, h: int) -> np.ndarray:
        """The predicted break of a struck cut over a window.  Outside the cut's region it repeats the edge."""
        key = (cut.plane, seed, cut.strike, cut.region)
        if key not in self._breaks:
            self._breaks[key] = self._surface(cut, seed)
        a0, b0, wide, high = cut.region
        rows = np.clip(np.arange(v0, v0 + h) - b0, 0, high - 1)
        cols = np.clip(np.arange(u0, u0 + w) - a0, 0, wide - 1)
        return self._breaks[key][np.ix_(rows, cols)]

    def window(self, plane: CutPlane, seed: int, u0: int, v0: int, w: int, h: int, cut: Cut | None = None):
        """Color and height for the lattice window [u0, u0+w) x [v0, v0+h).

        With a ``cut`` that records a strike, a source made by ``broken``
        gives the break predicted for that strike as the height.
        """
        if cut is not None and cut.strike is not None and self._surface is not None:
            return self.window(plane, seed, u0, v0, w, h)[0], self._struck(cut, int(seed), u0, v0, w, h)
        key = (plane, int(seed))
        kept = self._kept.get(key)
        if kept is None or not (kept[0] <= u0 and kept[1] <= v0 and u0 + w <= kept[0] + kept[2].shape[1]
                                and v0 + h <= kept[1] + kept[2].shape[0]):
            a0, b0, a1, b1 = u0, v0, u0 + w, v0 + h
            if kept is not None:        # grow the kept window to cover both, so a plane is held as one piece
                a0, b0 = min(a0, kept[0]), min(b0, kept[1])
                a1, b1 = max(a1, kept[0] + kept[2].shape[1]), max(b1, kept[1] + kept[2].shape[0])
            color, height = self._read(plane, int(seed), a0, b0, a1 - a0, b1 - b0)
            kept = self._kept[key] = (a0, b0, color, height)
        ku, kv, color, height = kept
        rows, cols = slice(v0 - kv, v0 - kv + h), slice(u0 - ku, u0 - ku + w)
        return color[rows, cols], height[rows, cols]

    def lift(self, cut: Cut, seed: int, u, v) -> np.ndarray:
        """How far the cut's surface stands off its plane at lattice positions (u, v), in object units.

        Positions may fall between lattice points.  The height is read
        bilinearly, so the surface is the one ``cap_mesh`` builds.
        """
        u, v = np.asarray(u, np.float64), np.asarray(v, np.float64)
        if cut.depth == 0 or u.size == 0:
            return np.zeros(u.shape)
        iu, iv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        u0, v0 = int(iu.min()), int(iv.min())
        _, height = self.window(cut.plane, seed, u0, v0, int(iu.max()) - u0 + 2, int(iv.max()) - v0 + 2, cut)
        height = height.astype(np.float64)
        i, j, fu, fv = iu - u0, iv - v0, u - iu, v - iv
        top = height[j, i] * (1.0 - fu) + height[j, i + 1] * fu
        bottom = height[j + 1, i] * (1.0 - fu) + height[j + 1, i + 1] * fu
        return ((top * (1.0 - fv) + bottom * fv) / HEIGHT_MAX - 0.5) * cut.depth


@dataclass
class Face:
    """The face one cut left on one piece.

    ``color`` (uint8), ``height`` (uint16) and ``mask`` cover the lattice
    window that starts at (u0, v0) on the cut's plane.  ``mask`` marks the
    pixels that belong to this piece: the rest of the window lies outside the
    object or beyond another cut.  The pixel grid is the same for the pieces
    on both sides.  ``side`` is -1 for the piece on the negative side of the
    plane, which sees the face from the positive side, and +1 for the other.
    """

    cut: Cut
    side: int
    u0: int
    v0: int
    color: np.ndarray
    height: np.ndarray
    mask: np.ndarray
    _height_wide: np.ndarray        # the height with one more pixel all round, for the normal map

    @property
    def depth_px(self) -> float:
        return self.cut.depth * self.cut.plane.pixels_per_unit

    def normal_map(self) -> np.ndarray:
        """uint8 normal map of the face as this piece shows it."""
        normal = normal_map_uint8(self._height_wide, self.depth_px)
        return normal if self.side < 0 else flip_normals(normal)

    def mesh(self, step: int = 1):
        """Triangles of this piece's part of the cut surface: ``(vertices, uvs, faces)``.

        Triangles are kept where all three corners belong to the piece, so the
        edge follows whole pixels.  They face out of the piece.
        """
        vertices, uvs, faces = cap_mesh(self.cut.plane, self.height, self.u0, self.v0, self.cut.depth, step)
        keep = self.mask[::step, ::step].reshape(-1)
        faces = faces[keep[faces].all(1)]
        used = np.unique(faces)
        index = np.full(len(vertices), -1, np.int64)
        index[used] = np.arange(len(used))
        faces = index[faces]
        return vertices[used], uvs[used], faces if self.side < 0 else flip_faces(faces)


@dataclass(frozen=True)
class Piece:
    """An object, or a piece of one: the uncut box plus the cuts that bound this piece.

    ``size`` is the uncut box in object units, centered on the origin of the
    object's frame.  ``break_depth`` is the relief depth of a hammer break in
    this material, in object units.  ``sides`` holds each cut with the side
    of it the piece lies on (-1 or +1), in the order the cuts were made.
    """

    material: str
    seed: int
    size: tuple[float, float, float]
    pixels_per_unit: float
    break_depth: float = 0.0
    sides: tuple[tuple[Cut, int], ...] = ()

    # --- cutting ------------------------------------------------------------------------------------

    def saw(self, point, normal) -> tuple["Piece", "Piece"]:
        """Cut flat through ``point`` across ``normal``.  Returns the pieces below and above the plane."""
        return self.split(Cut(CutPlane.from_point_normal(point, normal, self.pixels_per_unit), SAW))

    def hammer(self, point, normal, depth: float | None = None,
               energy: float | None = None) -> tuple["Piece", "Piece"]:
        """Break along the plane through ``point`` across ``normal``, with the material's relief.

        ``depth`` overrides the material's break depth.  With ``energy`` the
        cut records the strike: the blow lands at ``point`` with that energy
        (1 is an ordinary blow), and a source made by ``FaceSource.broken``
        predicts the break for it with the fracture network.  Without it the
        cut is a plain break.  Returns the pieces below and above the plane.
        """
        depth = self.break_depth if depth is None else depth
        plane = CutPlane.from_point_normal(point, normal, self.pixels_per_unit)
        pieces = self.split(Cut(plane, HAMMER, depth))
        if energy is None:
            return pieces
        # The struck face is this piece's face on the plane.  Record its window, with a margin, on a grid
        # of 8 pixels, and where on the plane the blow landed.
        u0, v0, w, h = pieces[0].face_window(len(self.sides))
        low_u, low_v = (u0 - STRIKE_MARGIN) // 8 * 8, (v0 - STRIKE_MARGIN) // 8 * 8
        high_u, high_v = -(-(u0 + w + STRIKE_MARGIN) // 8) * 8, -(-(v0 + h + STRIKE_MARGIN) // 8) * 8
        u_axis, v_axis = plane.axes
        at = np.asarray(point, np.float64) * self.pixels_per_unit
        strike = (round(float(at @ u_axis) * 8.0) / 8.0, round(float(at @ v_axis) * 8.0) / 8.0, float(energy))
        return self.split(Cut(plane, HAMMER, depth, strike, (low_u, low_v, high_u - low_u, high_v - low_v)))

    def strike(self, point, direction, energy: float = 1.0, source: FaceSource | None = None,
               depth: float | None = None, cracks: "crackmap.Cracks | None" = None,
               skin: FaceSource | None = None) -> tuple["Piece", ...]:
        """Hit the piece at ``point``, going in along ``direction``.  Returns the pieces it falls into.

        Cracks start at the point and run outward, and into the piece the way
        the hammer went.  Up to 45 degrees from straight on it goes in as
        given.  From a flatter blow it slips: it goes in at 45 degrees with
        less energy (``cracks.drive``).
        With ``cracks``, a trained crack network, the number of cracks and
        their directions are what the network predicts from the colors of the
        surface that faces the blow and of the stone behind it (``source``, and ``skin`` for a
        blow on the outside of the object).  The piece comes back alone when
        the network says that it holds.  A hit very close to an edge counts
        as one a little further in, because a hammer head is wide.

        Without ``cracks`` a rule decides.  The first crack runs right across
        the piece.  From an energy of 0.8 a second one leaves the point on one
        side of the first, and from 1.4 a third on the other side.  Cracks
        take the directions in which the material below the blow is darkest,
        because dark veins are weak.  Without a ``source`` the directions
        follow from the object's seed and the point alone.  A material with a
        grain that is hit across it splits once, along the grain.

        Every crack is a ``hammer`` cut through the point that records the
        blow, so the fracture network can shape it.  The pieces are found from
        the planes of the cracks; the relief is added on top of them.  (The
        page's demo also follows the bends the network draws.  A plane cannot.)
        """
        if not energy > 0:
            raise ValueError("energy must be positive")
        point, inward = np.asarray(point, np.float64), np.asarray(direction, np.float64)
        inward, energy = self._driven(point, inward / np.linalg.norm(inward), energy)
        grain = np.asarray(GRAIN.get(self.material, (0.0, 0.0, 0.0)))
        splits = 0 < np.linalg.norm(grain) and abs(grain @ inward) < 0.8
        lead = grain if splits else np.eye(3)[1 if abs(inward[1]) < 0.9 else 0]
        across = lead - (lead @ inward) * inward
        across /= np.linalg.norm(across)
        turned = np.cross(inward, across)

        def arm(degrees: float) -> np.ndarray:
            return np.cos(np.radians(degrees)) * across + np.sin(np.radians(degrees)) * turned

        if cracks is not None:
            if source is None:
                raise ValueError("the crack network needs a source for the colors inside the piece")
            point, arms = self._predicted_arms(point, inward, across, turned, energy, source, cracks, skin)
            return self._along(point, arms, arm, depth, energy)
        if splits:
            return self.hammer(point, arm(90), depth, energy)
        cost, half = self._arm_costs(point, arm, source), 180 // ARM_STEP
        # The crack that runs across the piece is the cheapest pair of opposite directions.
        first = min(range(half), key=lambda k: cost[k] + cost[k + half])
        if not np.isfinite(cost[first] + cost[first + half]):
            raise ValueError("no crack from that point passes through this piece")
        pieces = list(self._halves(point, arm(first * ARM_STEP + 90), depth, energy))
        # The directions between first and first + 180 degrees lie on the side of that crack its normal points into.
        sides = [(1, first), (0, first + half)]
        gap = ARM_GAP // ARM_STEP
        choices = []
        for number, start in sides:
            best = min(range(start + gap, start + half - gap + 1), key=lambda k: cost[k % len(cost)])
            choices.append((cost[best % len(cost)], number, best))
        wanted = 0 if energy < 0.8 else 1 if energy < 1.4 else 2
        for price, number, best in sorted(choices)[:wanted]:
            if np.isfinite(price):
                try:
                    pieces[number], other = pieces[number]._halves(point, arm(best * ARM_STEP + 90), depth, energy)
                except ValueError:          # this side of the first crack is too thin there to break again
                    continue
                pieces.append(other)
        return tuple(pieces)

    def _halves(self, point, normal, depth, energy) -> tuple["Piece", "Piece"]:
        """``hammer``, with the pieces in the order of ``normal`` as given: the one behind it, then the one it
        points into.  A plane keeps its normal with a fixed sign (``CutPlane.from_point_normal``), so ``hammer``
        alone gives them the other way round for half of all directions."""
        below, above = self.hammer(point, normal, depth, energy)
        same = above.sides[-1][0].plane.normal @ np.asarray(normal, np.float64) > 0
        return (below, above) if same else (above, below)

    def _along(self, point, arms, arm, depth, energy) -> tuple["Piece", ...]:
        """Break the piece along cracks that leave ``point`` at the angles ``arms``, in degrees."""
        if len(arms) < 2:
            return (self,)
        gap = lambda a, b: (b - a) % 360.0
        # The two cracks that run most nearly opposite each other share the first plane.
        i, j = min(combinations(arms, 2), key=lambda pair: abs(gap(*pair) - 180.0))
        if gap(i, j) > 180.0:
            i, j = j, i
        middle = i + gap(i, j) / 2.0
        pieces = list(self._halves(point, arm(middle), depth, energy))
        parts = [(middle + 90.0, 180.0), (middle - 90.0, 180.0)]      # where each part starts, and how wide it is
        for a in arms:
            if a in (i, j):
                continue
            number = next((k for k, (start, size) in enumerate(parts) if gap(start, a) < size), 0)
            start, size = parts[number]
            try:
                pieces[number], other = pieces[number]._halves(point, arm(a + 90.0), depth, energy)
            except ValueError:                  # the part is too thin there to break again
                continue
            pieces.append(other)
            parts[number] = (start, gap(start, a))
            parts.append((a, size - gap(start, a)))
        return tuple(pieces)

    def _driven(self, point, inward, energy):
        """How a blow at ``point`` goes in: its direction and its energy, after the hammer has slipped or not."""
        facing = [(abs(limit - normal @ point), normal) for normal, limit in self._halfspaces() if normal @ inward < -1e-9]
        gap, normal = min(facing, key=lambda f: f[0])
        if gap > self.break_depth / 2.0 + 2.0 / self.pixels_per_unit:       # not on the surface, so there is nothing to slip on
            return inward, energy
        inward, share = crackmap.drive(inward, normal)
        return inward, energy * share

    def _predicted_arms(self, point, inward, across, turned, energy, source, cracks, skin):
        """Where the crack network sends the cracks of a blow: the point they start at and their angles in degrees.

        The network reads a section across the blow.  Every place of it is a
        line through the piece along the blow, and its toughness comes from
        the color where that line enters and the colors along the way.
        """
        if not cracks.handles(self.material):
            raise ValueError(f"the crack network has not learned {self.material!r}")
        if not self.inside(point + inward * 2.0 / self.pixels_per_unit):
            raise ValueError("the blow does not land on this piece")
        ppu, axes, rows = self.pixels_per_unit, np.stack([across, turned]), self._halfspaces()
        corners = self.corners()
        edges = crackmap.outline((corners - point) @ axes.T * ppu)
        point = point + crackmap.inset(edges, (0.0, 0.0)) @ axes / ppu
        point = point + float(crackmap.columns(rows, point, inward)[0]) * inward            # back on the surface
        at = point + crackmap.polar_points() @ axes / ppu
        enter, leave, through = crackmap.columns(rows, at, inward)
        deep = float(((corners - point) @ inward).max())
        here = leave - enter > min(3.0 / ppu, 0.1 * deep)
        tough = np.ones(here.shape)
        if here.any():
            soft = lambda color: cracks.softness(color / 255.0, self.material)

            def colors(read, plane, places):                  # places (N, 3) on a plane
                u, v = [np.rint(places @ axis * ppu).astype(np.int64) for axis in plane.axes]
                u0, v0 = int(u.min()), int(v.min())
                return read(plane, u0, v0, int(u.max()) - u0 + 1, int(v.max()) - v0 + 1)[v - v0, u - u0]
            solid = lambda plane, u0, v0, w, h: source.window(plane, self.seed, u0, v0, w, h)[0]

            def outside(axis, sign):
                outer = new_object(self.material, self.seed, self.size, ppu).outer_face(axis, sign, skin)

                def read(plane, u0, v0, w, h):
                    down, along = np.arange(v0, v0 + h) - outer.v0, np.arange(u0, u0 + w) - outer.u0
                    return outer.color[np.ix_(down.clip(0, outer.color.shape[0] - 1), along.clip(0, outer.color.shape[1] - 1))]
                return read
            surface = at + enter[..., None] * inward
            top = np.ones(here.shape)
            for k in np.unique(through[here]):                # the first six rows are the faces of the box
                on, (normal, limit) = here & (through == k), rows[k]
                read = outside(k // 2, -1 if k % 2 == 0 else 1) if skin is not None and k < 6 else solid
                top[on] = soft(colors(read, CutPlane.from_point_normal(normal * limit, normal, ppu), surface[on]))
            low, high = float(enter[here].min()), float(leave[here].max())
            level = float(np.ptp(enter[here])) < 1.0 / ppu and float(np.ptp(leave[here])) < 1.0 / ppu
            layers = crackmap.DEPTHS if level else 2 * crackmap.DEPTHS
            body, total = np.zeros(here.shape), np.zeros(here.shape)
            for k in range(layers):
                z = low + (k + 0.5) / layers * (high - low)
                on = here & (enter <= z) & (z <= leave)
                if on.any():
                    share = np.exp(-2.0 * (z - enter[on]) / (leave[on] - enter[on]))         # as in depth_weights
                    plane = CutPlane.from_point_normal(point + z * inward, inward, ppu)
                    body[on] += share * soft(colors(solid, plane, at[on] + z * inward))
                    total[on] += share
            tough = np.where(here, 0.5 * top + 0.5 * np.where(total > 0, body / np.maximum(total, 1e-12), top), 1.0)
        section = [round(float(x), 2) + 0.0 for x in inward]          # + 0.0: a -0.0 would give another seed
        flaws = crackmap.flaws(zlib.crc32(repr((int(self.seed), *map(float, section))).encode()) >> 1,
                               at @ across * ppu, at @ turned * ppu)
        grain = np.asarray(GRAIN.get(self.material, (0.0, 0.0, 0.0)))
        x = crackmap.features(tough * np.exp(crackmap.DISORDER * flaws), here, energy, axes @ grain)
        arms = []
        for path in cracks.predict(x):
            far = np.arange(len(path) // 2, len(path))            # the angle of a crack: towards its far half
            r, turn = crackmap.rings()[far], path[far] * crackmap.TURN
            arms.append(float(np.degrees(np.arctan2((r * np.sin(turn)).sum(), (r * np.cos(turn)).sum()))) % 360.0)
        return point, arms

    def _arm_costs(self, point, arm, source: FaceSource | None) -> np.ndarray:
        """How tough the piece is in every direction a crack can take from ``point``; infinite where there is none.

        One value per ARM_STEP degrees: the mean brightness of the face a crack
        that way would open, in standard deviations, plus a hashed flaw.
        """
        half = 180 // ARM_STEP
        bright = np.full(2 * half, np.inf)
        for k in range(half):                        # one plane holds two opposite directions
            plane = CutPlane.from_point_normal(point, arm(k * ARM_STEP + 90), self.pixels_per_unit)
            try:
                halves = self.split(Cut(plane, SAW))
            except ValueError:
                continue
            window = halves[0].face_window(len(self.sides))
            if window is None:
                continue
            u0, v0, w, h = window
            uu, vv = np.meshgrid(np.arange(u0, u0 + w), np.arange(v0, v0 + h))
            at = plane.to_object(uu, vv)
            inside, along = self.inside(at), (at - point) @ arm(k * ARM_STEP)
            light = (np.zeros((h, w)) if source is None else
                     source.window(plane, self.seed, u0, v0, w, h)[0] @ np.array([0.299, 0.587, 0.114]))
            for index, part in ((k, along > 0), (k + half, along < 0)):
                if (inside & part).any():
                    bright[index] = light[inside & part].mean()
        there = np.isfinite(bright)
        if there.any():
            bright[there] = (bright[there] - bright[there].mean()) / (bright[there].std() or 1.0)
        spot = tuple(int(round(float(c) * self.pixels_per_unit)) for c in point)
        flaws = [zlib.crc32(repr((int(self.seed), spot, k)).encode()) / 2 ** 32 for k in range(2 * half)]
        return bright + 1.2 * np.array(flaws)

    def split(self, cut: Cut) -> tuple["Piece", "Piece"]:
        """The two pieces a cut leaves: the one on the negative side of the plane, then the other."""
        if cut.plane.pixels_per_unit != self.pixels_per_unit:
            raise ValueError("the cut must use the object's pixels per unit")
        if any(cut.plane == made.plane for made, _ in self.sides):
            raise ValueError("this piece already ends at that plane")
        distance = self.corners() @ cut.plane.normal - cut.plane.offset_px / self.pixels_per_unit
        reach = 1.0 / self.pixels_per_unit
        if distance.size == 0 or distance.min() > -reach or distance.max() < reach:
            raise ValueError("the plane does not pass through this piece")
        return (replace(self, sides=self.sides + ((cut, -1),)),
                replace(self, sides=self.sides + ((cut, +1),)))

    # --- the record ---------------------------------------------------------------------------------

    def to_dict(self) -> dict:
        """The whole record as plain values, ready for JSON."""
        return {"material": self.material, "seed": int(self.seed), "size": [float(s) for s in self.size],
                "pixels_per_unit": float(self.pixels_per_unit), "break_depth": float(self.break_depth),
                "cuts": [dict(cut.to_dict(), side=side) for cut, side in self.sides]}

    @classmethod
    def from_dict(cls, d: dict) -> "Piece":
        ppu = float(d["pixels_per_unit"])
        sides = tuple((Cut.from_dict(c, ppu), int(c["side"])) for c in d.get("cuts", ()))
        if any(side not in (-1, 1) for _, side in sides):
            raise ValueError("side must be -1 or +1")
        return cls(d["material"], int(d["seed"]), tuple(float(s) for s in d["size"]), ppu,
                   float(d.get("break_depth", 0.0)), sides)

    # --- geometry -----------------------------------------------------------------------------------

    @property
    def half(self) -> np.ndarray:
        """Half the box along each axis in object units, snapped to a whole number of pixels.

        The faces of a cut lie on an integer pixel lattice, which is one
        voxel per pixel when the solid is read.  Putting the sides of the box
        on that lattice makes two outer faces that meet on an edge, and
        three that meet at a corner, own the same voxels there, so they
        read the same color; an unsnapped box can leave a row of pixels
        belonging to one face but not to its neighbor.  It moves a side by
        at most half a pixel, and not at all when the box is already a
        whole number of pixels.
        """
        return np.array([round(s / 2.0 * self.pixels_per_unit) / self.pixels_per_unit for s in self.size])

    @property
    def half_px(self) -> tuple[int, int, int]:
        """``half`` in pixels: the box spans voxels -n to n along each axis."""
        return tuple(int(round(s / 2.0 * self.pixels_per_unit)) for s in self.size)

    def _halfspaces(self, skip: int | None = None, grow: float = 0.0):
        """Rows (normal, limit) with ``normal . p <= limit`` for the box and the planes of the cuts.

        Relief is left out.  With ``skip`` the cut of that index is left out,
        and every limit moves outward by ``grow`` plus half the relief depth
        of its own cut, which makes the region a safe outer bound of the piece.
        """
        rows = []
        for axis in range(3):
            for sign in (-1.0, 1.0):
                normal = np.zeros(3)
                normal[axis] = sign
                rows.append((normal, self.half[axis] + grow))
        for index, (cut, side) in enumerate(self.sides):
            if index == skip:
                continue
            extra = grow + cut.depth / 2.0 if skip is not None else 0.0      # skip = -1 grows without leaving a cut out
            rows.append((-side * cut.plane.normal, -side * cut.plane.offset_px / self.pixels_per_unit + extra))
        return rows

    @staticmethod
    def _meet(rows, fixed=()):
        """Points where three of the planes meet and no half-space is violated."""
        normals = np.array([n for n, _ in rows])
        limits = np.array([limit for _, limit in rows])
        found = []
        for chosen in combinations(range(len(rows)), 3 - len(fixed)):
            a = np.array([n for n, _ in fixed] + [normals[k] for k in chosen])
            if abs(np.linalg.det(a)) < 1e-9:
                continue
            point = np.linalg.solve(a, np.array([d for _, d in fixed] + [limits[k] for k in chosen]))
            if np.all(normals @ point <= limits + 1e-9):
                found.append(point)
        return np.array(found).reshape(-1, 3)

    def corners(self) -> np.ndarray:
        """Corners of the piece with every cut taken as its flat plane, as (N, 3) object-space points."""
        return self._meet(self._halfspaces())

    def centre(self) -> np.ndarray:
        """Middle of the piece's corners.  Useful for pulling pieces apart in a picture."""
        corners = self.corners()
        return corners.mean(0) if len(corners) else np.zeros(3)

    def offset(self, index: int, points, source: FaceSource | None = None) -> np.ndarray:
        """Signed distance of points from the surface of cut ``index``, along its normal.

        Negative on the negative side.  The relief is read from ``source``;
        without one the cut counts as its flat plane.
        """
        cut = self.sides[index][0]
        p = np.asarray(points, np.float64)
        flat = p.reshape(-1, 3)
        plane = cut.plane
        s = flat @ plane.normal - plane.offset_px / self.pixels_per_unit
        if cut.depth > 0 and source is not None:
            near = np.abs(s) <= cut.depth / 2.0         # elsewhere the relief cannot change the sign
            if near.any():
                u_axis, v_axis = plane.axes
                q = flat[near] * self.pixels_per_unit
                s[near] -= source.lift(cut, self.seed, q @ u_axis, q @ v_axis)
        return s.reshape(p.shape[:-1])

    def inside(self, points, source: FaceSource | None = None, skip: int | None = None) -> np.ndarray:
        """Which object-space points (..., 3) belong to this piece.

        Every point of the uncut box belongs to exactly one of the pieces it
        was cut into: a point exactly on a cut surface goes to the piece on
        the positive side.  With ``skip`` the cut of that index is not tested.
        """
        p = np.asarray(points, np.float64)
        flat = p.reshape(-1, 3)
        half = self.half
        ok = np.all(np.abs(flat) <= half + 1e-9, axis=-1)
        for index, (_, side) in enumerate(self.sides):
            if index != skip and ok.any():
                offset = self.offset(index, flat[ok], source)
                ok[ok] = offset >= 0 if side > 0 else offset < 0
        return ok.reshape(p.shape[:-1])

    # --- faces --------------------------------------------------------------------------------------

    def face_window(self, index: int) -> tuple[int, int, int, int] | None:
        """Lattice window (u0, v0, w, h) on the plane of cut ``index`` that holds this piece's face.

        None when the piece does not reach that cut.  The window is an outer
        bound, and ``cut_face`` marks the pixels that really belong.
        """
        cut = self.sides[index][0]
        plane = cut.plane
        rows = self._halfspaces(skip=index, grow=cut.depth / 2.0)
        points = self._meet(rows, fixed=[(plane.normal, plane.offset_px / self.pixels_per_unit)])
        if len(points) < 3:
            return None
        u_axis, v_axis = plane.axes
        u, v = points @ u_axis * self.pixels_per_unit, points @ v_axis * self.pixels_per_unit
        u0, v0 = int(np.floor(u.min())) - 1, int(np.floor(v.min())) - 1
        return u0, v0, int(np.ceil(u.max())) + 2 - u0, int(np.ceil(v.max())) + 2 - v0

    def cut_face(self, index: int, source: FaceSource) -> Face | None:
        """Color, relief and outline of the face that cut ``index`` left on this piece.

        The pieces on the two sides of a cut get the same color and height on
        the same pixel grid.  Returns None when the piece does not reach the cut.
        """
        window = self.face_window(index)
        if window is None:
            return None
        cut, side = self.sides[index]
        u0, v0, w, h = window
        color, wide = source.window(cut.plane, self.seed, u0 - 1, v0 - 1, w + 2, h + 2, cut)
        color = color[1:-1, 1:-1]
        if cut.depth == 0:
            wide = np.full_like(wide, FLAT)
        height = wide[1:-1, 1:-1]
        lift = (height.astype(np.float64) / HEIGHT_MAX - 0.5) * cut.depth
        uu, vv = np.meshgrid(np.arange(u0, u0 + w), np.arange(v0, v0 + h))
        mask = self.inside(cut.plane.to_object(uu, vv, lift), source, skip=index)
        return Face(cut, side, u0, v0, color, height, mask, wide) if mask.any() else None

    def faces(self, source: FaceSource) -> dict[int, Face]:
        """Every cut face of this piece, by the index of its cut."""
        found = {index: self.cut_face(index, source) for index in range(len(self.sides))}
        return {index: face for index, face in found.items() if face is not None}

    def outer_face(self, axis: int, sign: int, skin: FaceSource, cuts: FaceSource | None = None) -> Face | None:
        """Color and outline of one outer face of the box on this piece.

        ``axis`` is 0, 1 or 2 and ``sign`` is -1 or +1: the face at
        ``sign * half[axis]`` (``size / 2``, snapped to whole pixels).  The
        color is read from ``skin``, the source for the outside of objects:
        the 2D texture model (``FaceSource.planar``) or a 3D solid
        (``FaceSource.solid``).  With a solid the outside is the same field
        the cuts show, so veins continue from the outside onto every cut, and
        the faces that meet on an edge or at a corner read the same voxels
        there (see ``texsynth.cube`` for padding that carries the pattern
        across an edge).  It depends on the object's seed and on the
        face, not on the cuts, so a piece keeps the part of the outside it
        had before it was cut off.  ``cuts`` is the source the cut faces use,
        which supplies the relief that shapes the outline; without it the
        outline follows the flat planes.  The face is flat, and it lies on
        the pixel lattice, on the snapped box.  With a 2D texture, on the four
        faces that contain the object's x axis the texture is laid with its
        horizontal direction along x, the way the solid is trained, so a
        material with a grain keeps one direction inside and out.  Returns
        None when the piece has no part of that face.
        """
        if axis not in (0, 1, 2) or sign not in (-1, 1):
            raise ValueError("axis must be 0, 1 or 2 and sign -1 or +1")
        normal = np.zeros(3)
        normal[axis] = 1.0
        level = sign * self.half[axis]
        plane = CutPlane.from_point_normal(level * normal, normal, self.pixels_per_unit)
        points = self._meet(self._halfspaces(skip=-1), fixed=[(normal, level)])
        if len(points) < 3:
            return None
        u_axis, v_axis = plane.axes
        u, v = points @ u_axis * self.pixels_per_unit, points @ v_axis * self.pixels_per_unit
        u0, v0 = int(np.floor(u.min())) - 1, int(np.floor(v.min())) - 1
        w, h = int(np.ceil(u.max())) + 2 - u0, int(np.ceil(v.max())) + 2 - v0
        if abs(v_axis[0]) > 0.5 and not skin.volumetric:  # x runs along v here: read the texture turned
            color = skin.window(plane, self.seed, v0, u0, h, w)[0].transpose(1, 0, 2)
        else:
            color = skin.window(plane, self.seed, u0, v0, w, h)[0]
        uu, vv = np.meshgrid(np.arange(u0, u0 + w), np.arange(v0, v0 + h))
        on_box = plane.to_object(uu, vv)
        on_box[..., axis] = level                      # the lattice plane may sit a fraction of a pixel off the box
        mask = self.inside(on_box, cuts)
        if not mask.any():
            return None
        flat = np.full((h + 2, w + 2), FLAT, np.uint16)
        return Face(Cut(plane, SAW), -sign, u0, v0, color, flat[1:-1, 1:-1], mask, flat)

    def outer_faces(self, skin: FaceSource, cuts: FaceSource | None = None) -> dict[tuple[int, int], Face]:
        """Every outer face this piece has part of, by (axis, sign)."""
        found = {(axis, sign): self.outer_face(axis, sign, skin, cuts) for axis in range(3) for sign in (-1, 1)}
        return {key: face for key, face in found.items() if face is not None}


def new_object(material: str, seed: int, size, pixels_per_unit: float, break_depth: float = 0.0) -> Piece:
    """An uncut object: a box of ``size`` object units of one material, with its own seed and frame."""
    size = tuple(float(s) for s in size)
    if len(size) != 3 or min(size) <= 0:
        raise ValueError("size must be three positive lengths")
    if pixels_per_unit <= 0 or break_depth < 0:
        raise ValueError("pixels_per_unit must be positive and break_depth cannot be negative")
    return Piece(material, int(seed), size, float(pixels_per_unit), float(break_depth))


def break_depth_of(checkpoint: dict, pixels_per_unit: float, default_px: float = 30.0) -> float:
    """Relief depth of a hammer break, in object units, for a model trained by scripts/train/train_solid.py.

    A model trained on simulated breaks records the depth of those breaks in
    voxels.  One trained on a weathered height map records the strength that
    fits the photographed normals.  ``default_px`` is used when it has neither.
    Simulated breaks of stone are steeper than real ones, so only
    ``LEARNED_RELIEF`` of their depth is used.
    """
    voxels = checkpoint.get("voxels_per_unit") or checkpoint.get("normal_strength") or default_px
    if checkpoint.get("relief") == "fracture" and checkpoint.get("texture") not in GRAIN:
        voxels = LEARNED_RELIEF * voxels
    return float(voxels) / float(pixels_per_unit)
