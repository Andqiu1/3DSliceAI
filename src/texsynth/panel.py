"""What a blow does to a wall, a roof or a floor: a thin panel that bends, cracks and throws pieces out.

``texsynth.blow`` simulates a solid block, where cracks run through the depth.  A wall is different: it is thin,
it bends away from the hammer, and it is made of units with weak joints between them.  This module simulates that,
to teach ``texsynth.panelnet`` where a village's walls break:

  the panel     a sheet of points 2 cm apart.  Each can move out of the wall and tilt two ways, and carries on to
                its eight neighbours through small beams that resist shear, bending and twist.
  the blow      a push over the tool's footprint: a round patch for a hammer, a point for a pickaxe, a line for an axe.
  the breaking  a beam breaks for good when it is strained past its strength.  The load then moves to its
                neighbours, which is what makes a crack run.  Bending makes cracks that run away from the blow, and
                shear punches a hole around it.
  the material  every beam has its own strength.  Mortar is much weaker than brick, so cracks step along the joints.
                Wood is strong along its fibres and weak across them, so it splits into long splinters, and two planks
                are hardly joined at all.  Rotten wood has lost most of its strength along the fibres and is full of
                soft spots, so it crumbles.

Nothing here says how many cracks there are or where they go.  It is a simplification: the panel has no thickness of
its own (only its stiffness against bending), broken faces do not rub, and what flies off does not hit anything.

Lengths are in points of the grid (2 cm), and a strength of 1 is an unbroken unit of brick.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

SIZE = 128                       # points a side: 2.56 m
CELL = 2                         # points a side of a cell of the game's grid (4 cm)
DT = 0.45
STEPS = 700
CONTACT = 60                     # steps the tool stays in contact; the push is spread over them
SHEAR_SHARE = 0.35               # how much of a beam's strain is shear, when it comes to breaking
SHEAR, TWIST = 0.30, 0.35        # stiffness of a beam against shear, and against twist as a share of bending
DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))     # (dx, dy)


def _ends(dx, dy):
    """Slices (y, x) of the two ends of every beam in a direction."""
    x0, x1 = slice(0, -dx if dx else None), slice(dx, None)
    if dy >= 0:
        return (slice(0, -dy if dy else None), x0), (slice(dy, None), x1)
    return (slice(-dy, None), x0), (slice(0, dy), x1)


def beam_strengths(unit, joint_x, joint_y, along, across, grain_x):
    """Strength of the beams in the four directions, each (N, H, W) stored at the beam's first end.

    unit      (N, H, W)  strength of the material at a point, with its flaws
    joint_x   (N, H, W)  what a joint leaves of it between a point and its neighbour in x (1: no joint)
    joint_y   (N, H, W)  the same for the neighbour in y
    along, across  (N,)  strength of a beam along the fibres and across them (both 1: no grain)
    grain_x   (N,)       1 if the fibres run along x, 0 if along y
    """
    a, c, g = (v[:, None, None] for v in (along, across, grain_x))
    out = []
    for dx, dy in DIRECTIONS:
        (iy, ix), (jy, jx) = _ends(dx, dy)
        s = torch.zeros_like(unit)
        u = torch.minimum(unit[:, iy, ix], unit[:, jy, jx])
        if dy == 0:
            k, f = joint_x[:, iy, ix], g * a + (1 - g) * c
        elif dx == 0:
            k, f = joint_y[:, iy, ix], g * c + (1 - g) * a
        else:                                       # a diagonal passes the joints of both ways round
            top = joint_x[:, iy, ix] if dy > 0 else joint_x[:, jy, slice(0, -1)]
            low = joint_x[:, jy, slice(0, -1)] if dy > 0 else joint_x[:, iy, ix]
            r0, r1 = (iy, jy) if dy > 0 else (jy, iy)
            left, right = joint_y[:, r0, ix], joint_y[:, r0, jx]
            k = 0.5 * (torch.minimum(top, right) + torch.minimum(left, low)) if dy > 0 else 0.5 * (torch.minimum(top, left) + torch.minimum(low, right))
            f = 2.0 / (1.0 / a + 1.0 / c)
        s[:, iy, ix] = u * k * f
        out.append(s)
    return out


def _advance(w, p, q, v, vp, vq, a0, a1, a2, a3, l0, l1, l2, l3, bend, inertia, edge, keep):
    """One time step: the forces of all beams, those strained past their limit gone for good, then the motion."""
    alive, limit = [a0, a1, a2, a3], (l0, l1, l2, l3)
    fw = torch.zeros_like(w); fp = torch.zeros_like(w); fq = torch.zeros_like(w)
    for d, (dx, dy) in enumerate(DIRECTIONS):
        (iy, ix), (jy, jx) = _ends(dx, dy)
        L = math.hypot(dx, dy); nx, ny = dx / L, dy / L
        k = SHEAR / L
        pi, pj, qi, qj = p[:, iy, ix], p[:, jy, jx], q[:, iy, ix], q[:, jy, jx]
        si, sj, ti, tj = pi * nx + qi * ny, pj * nx + qj * ny, qi * nx - pi * ny, qj * nx - pj * ny
        shear = (w[:, jy, jx] - w[:, iy, ix]) / L - 0.5 * (si + sj)
        curve, twist = (sj - si) / L, (tj - ti) / L
        strain = (SHEAR_SHARE * shear) ** 2 + (edge * curve) ** 2 + 0.3 * (edge * twist) ** 2
        alive[d] = alive[d] * (strain <= limit[d]).float()
        on = alive[d] * k
        qs = on * shear * L
        m, t = on * bend * curve * L, on * bend * twist * (TWIST * L)
        half = 0.5 * L * qs
        dsi, dsj = half + m, half - m                      # minus the gradient of the energy
        pad = lambda a, end: F.pad(a, _padding(dx, dy, end))
        fw = fw + pad(qs, 0) - pad(qs, 1)
        fp = fp + pad(dsi * nx - t * ny, 0) + pad(dsj * nx + t * ny, 1)
        fq = fq + pad(dsi * ny + t * nx, 0) + pad(dsj * ny - t * nx, 1)
    v = (v + DT * fw) * keep; vp = (vp + DT * fp / inertia) * keep; vq = (vq + DT * fq / inertia) * keep
    return w + DT * v, p + DT * vp, q + DT * vq, v, vp, vq, *alive


def _padding(dx, dy, end):
    """Padding (left, right, top, bottom) that puts the values of the beams at their first (0) or second (1) end."""
    left, right = (0, dx) if end == 0 else (dx, 0)
    if dy >= 0:
        top, low = (0, dy) if end == 0 else (dy, 0)
    else:
        top, low = (-dy, 0) if end == 0 else (0, -dy)
    return left, right, top, low


_FAST = None


def _advance_fast():
    """The same step compiled for the GPU, where making one kernel of its hundreds of small operations pays off."""
    global _FAST
    if _FAST is None:
        _FAST = torch.compile(_advance)
    return _FAST


@torch.no_grad()
def strike(solid, held, strengths, push, thick, steps=STEPS, damping=0.0015, contact=CONTACT):
    """Simulate one blow on each of N panels.

    solid (N, H, W) bool, held (N, H, W) bool: points that cannot move (the ground, a wall that meets this one)
    strengths  list of four (N, H, W) from ``beam_strengths``
    push  (N, H, W)  speed the tool would give each point if nothing held it, over `contact` steps
    thick (N,)       thickness of the panel, in points
    Returns (broken: four bool (N, H, W), speed (N, H, W), moved (N, H, W)).
    """
    w = torch.zeros_like(push); p = torch.zeros_like(push); q = torch.zeros_like(push)
    v, vp, vq = torch.zeros_like(push), torch.zeros_like(push), torch.zeros_like(push)
    bend = (thick ** 2 / 12.0)[:, None, None]
    inertia = bend.clamp(min=0.25)
    free = (solid & ~held).float()
    ends = [_ends(dx, dy) for dx, dy in DIRECTIONS]
    alive, limit = [], []
    for ((iy, ix), (jy, jx)), k in zip(ends, strengths):
        alive.append((solid[:, iy, ix] & solid[:, jy, jx]).float())
        limit.append(k[:, iy, ix].clamp(min=1e-4) ** 2)
    edge = (0.5 * thick)[:, None, None]                    # the outer skin of the panel stretches most
    advance = _advance_fast() if push.device.type == "cuda" else _advance
    given = push / contact
    none = torch.zeros_like(push)
    for step in range(steps):
        w, p, q, v, vp, vq, *alive = advance(w, p, q, v + (given if step < contact else none), vp, vq, *alive, *limit, bend, inertia, edge, free * (1.0 - damping))
    broken = []
    for d, ((iy, ix), (jy, jx)) in enumerate(ends):
        b = torch.zeros_like(solid)
        b[:, iy, ix] = (alive[d] < 0.5) & solid[:, iy, ix] & solid[:, jy, jx]
        broken.append(b)
    return broken, v, w


def cell_edges(per_beam, valid):
    """Mean over the beams that cross each edge of the 4 cm cells: (right edge, lower edge), each (N, H/2, W/2).

    per_beam, valid: four (N, H, W), stored at each beam's first end.  Edges without a beam give 0."""
    n, h, w = per_beam[0].shape
    right_s = per_beam[0].new_zeros(n, h, w, dtype=torch.float32); right_n = torch.zeros_like(right_s)
    down_s = torch.zeros_like(right_s); down_n = torch.zeros_like(right_s)
    for (dx, dy), b, ok in zip(DIRECTIONS, per_beam, valid):
        b, ok = b.float() * ok.float(), ok.float()
        if dx:
            right_s += b; right_n += ok                     # crosses the border right of its first end
        if dy > 0:
            down_s += b; down_n += ok
        elif dy < 0:                                        # first end below: crosses the border above it
            down_s[:, :-1] += b[:, 1:]; down_n[:, :-1] += ok[:, 1:]
    fold_r = lambda a: a[:, :, 1::2].reshape(n, h // 2, 2, w // 2).sum(2)
    fold_d = lambda a: a[:, 1::2, :].reshape(n, h // 2, w // 2, 2).sum(3)
    return fold_r(right_s) / fold_r(right_n).clamp(min=1), fold_d(down_s) / fold_d(down_n).clamp(min=1)


# ---- Random panels to learn from -----------------------------------------------------------------------------------

def smooth_noise(n, size, cells, device, gen):
    """Values with mean 0 and spread about 1 that change over size / cells points."""
    x = torch.randn(n, 1, cells + 3, cells + 3, device=device, generator=gen)
    x = F.interpolate(x, size=(size * (cells + 3) // cells + 1,) * 2, mode="bicubic", align_corners=False)[:, 0]
    return x[:, :size, :size]


def _u(n, lo, hi, device, gen):
    return lo + (hi - lo) * torch.rand(n, device=device, generator=gen)


def unit_joints(n, size, device, gen, wide, tall, stagger, uneven):
    """Joints of a wall of units: True on the beams (to the right, downwards) that cross one."""
    yy = torch.arange(size, device=device).float()[None].repeat(n, 1)
    xx = yy.clone()
    # Courses of slightly different heights: warp the coordinate, then count.
    warp = lambda c, p, k: c + uneven[:, None] * p[:, None] * 0.35 * torch.sin(c / p[:, None] * 2.1 + k[:, None])
    k = _u(n, 0, 6.28, device, gen); k2 = _u(n, 0, 6.28, device, gen)
    row = torch.floor(warp(yy, tall, k) / tall[:, None] + _u(n, 0, 1, device, gen)[:, None] + 1000)          # (n, size)
    salt = torch.rand(n, 4096, device=device, generator=gen)
    shift = torch.gather(salt, 1, row.long() % 4096)
    offset = (row % 2) * stagger[:, None] * 0.5 + shift * uneven[:, None] * 0.6
    col = torch.floor(warp(xx, wide, k2)[:, None, :] / wide[:, None, None] + offset[:, :, None] + 1000)     # (n, size, size)
    right = torch.zeros(n, size, size, dtype=torch.bool, device=device); down = right.clone()
    right[:, :, :-1] = col[:, :, 1:] != col[:, :, :-1]
    down[:, :-1] = (row[:, 1:] != row[:, :-1])[:, :, None]
    return right, down


KINDS = ("brick", "stone", "plaster", "tile", "wood", "rotten")


def random_panels(n, device, gen, heights=None, size=SIZE, kind=None):
    """N random blows: {"solid", "held", "strengths", "push", "thick", "kind"}.  `heights`: {kind: (M, H, W) in
    [0, 1]}, height maps of real materials 2 mm a pixel, whose valleys are used as the joints of half the walls."""
    kinds = torch.randint(0, len(KINDS), (n,), device=device, generator=gen) if kind is None else torch.full((n,), KINDS.index(kind), device=device)
    is_ = {k: kinds == i for i, k in enumerate(KINDS)}
    pick = lambda table: torch.tensor([table[k] for k in KINDS], device=device)[kinds]
    rnd = lambda lo, hi: _u(n, 0, 1, device, gen) * (pick(hi) - pick(lo)) + pick(lo)
    wide = rnd(dict(brick=8, stone=16, plaster=8, tile=7, wood=60, rotten=40), dict(brick=17, stone=40, plaster=9, tile=16, wood=160, rotten=120))
    tall = rnd(dict(brick=3.5, stone=8, plaster=8, tile=7, wood=5, rotten=5), dict(brick=8, stone=18, plaster=9, tile=18, wood=13, rotten=13))
    joint = rnd(dict(brick=.12, stone=.12, plaster=1., tile=.05, wood=.02, rotten=.02), dict(brick=.5, stone=.5, plaster=1., tile=.35, wood=.2, rotten=.35))
    level = rnd(dict(brick=.8, stone=1.1, plaster=.35, tile=.45, wood=.8, rotten=.18), dict(brick=1.25, stone=2., plaster=.8, tile=.9, wood=1.6, rotten=.5))
    along = rnd(dict(brick=1, stone=1, plaster=1, tile=1, wood=2.5, rotten=.9), dict(brick=1, stone=1, plaster=1, tile=1, wood=5, rotten=1.6))
    across = rnd(dict(brick=1, stone=1, plaster=1, tile=1, wood=.3, rotten=.45), dict(brick=1, stone=1, plaster=1, tile=1, wood=.6, rotten=.8))
    rough = rnd(dict(brick=.06, stone=.06, plaster=.08, tile=.06, wood=.12, rotten=.3), dict(brick=.2, stone=.2, plaster=.25, tile=.2, wood=.3, rotten=.6))
    thick = rnd(dict(brick=4, stone=6, plaster=3, tile=2, wood=1.6, rotten=1.6), dict(brick=11, stone=14, plaster=7, tile=4, wood=3.5, rotten=3.5))
    uneven = _u(n, 0, 1, device, gen) * pick(dict(brick=.8, stone=1., plaster=0., tile=.5, wood=.6, rotten=.8))
    grain_x = torch.ones(n, device=device)

    # Flaws: some change slowly, some from point to point; wood's run along its fibres.
    slow, mid, fine = smooth_noise(n, size, 6, device, gen), smooth_noise(n, size, 24, device, gen), torch.randn(n, size, size, device=device, generator=gen)
    streak = torch.randn(n, 1, size, size, device=device, generator=gen)
    streak = F.avg_pool2d(F.pad(streak, (10, 10, 0, 0), mode="reflect"), (1, 21), 1)[:, 0] * 21 ** 0.5
    grained = (is_["wood"] | is_["rotten"])[:, None, None]
    flaw = torch.where(grained, 0.35 * slow + 0.35 * mid + 0.8 * streak, 0.45 * slow + 0.45 * mid + 0.6 * fine)
    unit = level[:, None, None] * torch.exp(rough[:, None, None] * flaw)

    right, down = unit_joints(n, size, device, gen, wide, tall, torch.where(is_["tile"], _u(n, 0, 1, device, gen).round(), torch.ones(n, device=device)), uneven)
    j = joint[:, None, None] * torch.exp(0.25 * smooth_noise(n, size, 16, device, gen))
    jx = torch.where(right, j, torch.ones_like(j)); jy = torch.where(down, j, torch.ones_like(j))
    if heights:
        for name, maps in heights.items():                 # valleys of real height maps in place of the drawn joints
            use = (is_[name] & (_u(n, 0, 1, device, gen) < 0.6)).nonzero()[:, 0]
            if not len(use):
                continue
            crops = []
            for _ in range(len(use)):
                m = maps[int(torch.randint(0, len(maps), (1,), generator=gen, device=device))]
                a, b = (int(v) for v in torch.randint(0, m.shape[0], (2,), generator=gen, device=device))
                m = torch.roll(m, (-a, -b), (0, 1))
                m = m.repeat(math.ceil(size * 10 / m.shape[0]), math.ceil(size * 10 / m.shape[1]))[: size * 10, : size * 10]
                crops.append(m)
            vx, vy = joint_share(torch.stack(crops))
            jx[use] = 1 - vx * (1 - j[use].clamp(max=1)); jy[use] = 1 - vy * (1 - j[use].clamp(max=1))
    jx, jy = jx.clamp(max=1.2), jy.clamp(max=1.2)

    # Half the grained panels have their boards upright: turn those.
    turn = grained[:, 0, 0] & (_u(n, 0, 1, device, gen) < 0.5)
    unit = torch.where(turn[:, None, None], unit.transpose(1, 2), unit)
    jx, jy = torch.where(turn[:, None, None], jy.transpose(1, 2), jx), torch.where(turn[:, None, None], jx.transpose(1, 2), jy)
    grain_x = torch.where(turn, torch.zeros_like(grain_x), grain_x)

    # The panel around the blow: where it ends, what holds it, windows, doors and older holes.
    c = torch.arange(size, device=device) - size // 2 + 0.5
    Y, X = c[None, :, None], c[None, None, :]
    far = lambda p_edge: torch.where(_u(n, 0, 1, device, gen) < p_edge, _u(n, 4, 62, device, gen).round() // CELL * CELL, torch.full((n,), 200.0, device=device))[:, None, None]
    left, right_, top, low = far(0.45), far(0.45), far(0.5), far(0.6)
    solid = (X > -left) & (X < right_) & (Y > -top) & (Y < low)
    border = torch.zeros(n, size, size, dtype=torch.bool, device=device)
    rim = 1
    border[:, :rim] = True; border[:, -rim:] = True; border[:, :, :rim] = True; border[:, :, -rim:] = True      # the wall goes on
    hold = lambda p_hold: (_u(n, 0, 1, device, gen) < p_hold)[:, None, None]
    held = border | (hold(.8) & (X < -left + 1)) | (hold(.8) & (X > right_ - 1)) | (hold(.35) & (Y < -top + 1)) | (hold(.95) & (Y > low - 1))
    for _ in range(3):
        on = hold(.3)
        cx, cy = _u(n, -50, 50, device, gen)[:, None, None], _u(n, -50, 50, device, gen)[:, None, None]
        hw, hh = (_u(n, 8, 28, device, gen).round() // CELL * CELL)[:, None, None], (_u(n, 8, 40, device, gen).round() // CELL * CELL)[:, None, None]
        cx, cy = cx // CELL * CELL, cy // CELL * CELL
        box = ((X - cx).abs() < hw) & ((Y - cy).abs() < hh)
        wob = 1 + 0.35 * mid + 0.3 * slow
        blob = ((X - cx) ** 2 + (Y - cy) ** 2).sqrt() < 0.8 * hw * wob
        hole = torch.where(hold(.5), box, blob)
        solid &= ~(on & hole)
    core = (X.abs() < 6) & (Y.abs() < 6)
    solid = solid | core
    held = held & solid & ~core
    # A panel nothing holds would only fly away.
    loose = held.flatten(1).sum(1) == 0
    held[loose] |= (border | (Y > size // 2 - 3))[0 if border.shape[0] == 1 else loose] & solid[loose]
    # Cells of the game's grid are all solid or all empty.
    solid = F.max_pool2d(solid.float()[:, None], CELL)[:, 0].repeat_interleave(CELL, 1).repeat_interleave(CELL, 2) > 0.5

    push, tool = random_push(n, X, Y, thick, device, gen)
    push = push * _logu(n, 0.1, 3.5, device, gen)[:, None, None]
    s = beam_strengths(unit * 0.05, jx, jy, along, across, grain_x)
    return {"solid": solid, "held": held & solid, "strengths": s, "push": push * solid, "thick": thick, "kind": kinds, "tool": tool}


def _logu(n, lo, hi, device, gen):
    return torch.exp(_u(n, math.log(lo), math.log(hi), device, gen))


def random_push(n, X, Y, thick, device, gen):
    """Footprints of a hammer, a pickaxe and an axe near the middle of the patch: (N, H, W), and which tool (0, 1, 2)."""
    tool = torch.randint(0, 3, (n,), device=device, generator=gen)
    x, y = X - _u(n, -1, 1, device, gen)[:, None, None], Y - _u(n, -1, 1, device, gen)[:, None, None]
    return footprint(tool, x, y, _u(n, 0, math.pi, device, gen), 0.4 * thick + _u(n, 0, 10, device, gen)), tool


def footprint(tool, x, y, angle, spread):
    """The push of a hammer (0), a pickaxe (1) or an axe whose edge runs at `angle` (2) on the points (x, y) from
    its middle: 1 at the middle of a hammer's.  `spread` (N,) in points: how far the push fans out on its way
    through the panel, so a thick wall and a heavy blow give way over a wider patch."""
    a = angle[:, None, None]
    u, v = x * torch.cos(a) + y * torch.sin(a), -x * torch.sin(a) + y * torch.cos(a)
    t, f = tool[:, None, None], (spread ** 2)[:, None, None]
    bell = lambda su, sv: torch.exp(-0.5 * (u ** 2 / (su ** 2 + f) + v ** 2 / (sv ** 2 + f)))
    hammer = bell(2.2, 2.2)
    pick = 1.5 * torch.exp(-0.5 * (x ** 2 + y ** 2) / (0.9 ** 2 + 0.12 * f)) + 0.25 * hammer      # goes in at a point
    axe = 1.4 * torch.exp(-0.5 * (u ** 2 / (3.6 ** 2 + 0.3 * f) + v ** 2 / (0.8 ** 2 + 0.05 * f))) + 0.2 * hammer
    return torch.where(t == 0, hammer, torch.where(t == 1, pick, axe))


def joint_share(h):
    """How much of a joint lies between neighbouring points of a height map 2 mm a pixel (10 px a point):
    (right, down), 0 no joint to 1 a joint, each (N, H, W).  A joint is a valley that runs along the border."""
    n, H, W = h.shape
    low = F.avg_pool2d(h[:, None], 41, 1, 20, count_include_pad=False)[:, 0]
    dip = ((low - h) / 0.22).clamp(0, 1)                                     # how far under its surroundings
    size = H // 10
    # mean along the border, then the deepest line within 1 cm of it
    along_y = dip.reshape(n, size, 10, W).mean(2)                            # (n, size, W)
    r = F.max_pool1d(along_y, 11, 1, 5)[:, :, 9::10]
    along_x = dip.reshape(n, H, size, 10).mean(3).transpose(1, 2)
    d = F.max_pool1d(along_x, 11, 1, 5)[:, :, 9::10].transpose(1, 2)
    sharpen = lambda a: ((a - 0.3) / 0.35).clamp(0, 1)
    return sharpen(r), sharpen(d)


def features(p):
    """What the network reads for these panels, on the game's 4 cm cells: (N, 7, H/2, W/2)."""
    solid, thick = p["solid"], p["thick"]
    valid = []
    for dx, dy in DIRECTIONS:
        (iy, ix), (jy, jx) = _ends(dx, dy)
        v = torch.zeros_like(solid); v[:, iy, ix] = solid[:, iy, ix] & solid[:, jy, jx]; valid.append(v)
    log_s = [torch.log(s.clamp(min=1e-4) / 0.05) for s in p["strengths"]]
    sx, _ = cell_edges([log_s[0]] * 1 + [torch.zeros_like(log_s[0])] * 3, [valid[0]] + [torch.zeros_like(valid[0])] * 3)
    _, sy = cell_edges([torch.zeros_like(log_s[1]), log_s[1], torch.zeros_like(log_s[1]), torch.zeros_like(log_s[1])],
                       [torch.zeros_like(valid[1]), valid[1], torch.zeros_like(valid[1]), torch.zeros_like(valid[1])])
    pool = lambda a: F.avg_pool2d(a.float()[:, None], CELL)[:, 0]
    push = pool(p["push"])
    n, h, w = sx.shape
    flat = torch.log2(thick / 5.0)[:, None, None].expand(n, h, w)
    held = F.max_pool2d(p["held"].float()[:, None], CELL)[:, 0]
    return torch.stack([sx / 2, sy / 2, pool(solid), held, torch.log1p(4 * push), (push / 2).clamp(max=3), flat], 1)


def targets(p, broken, speed):
    """What the network should say: (N, 3, H/2, W/2): the share of broken beams across each cell's right edge and
    lower edge, and the speed the cell leaves with."""
    solid = p["solid"]
    valid = []
    for dx, dy in DIRECTIONS:
        (iy, ix), (jy, jx) = _ends(dx, dy)
        v = torch.zeros_like(solid); v[:, iy, ix] = solid[:, iy, ix] & solid[:, jy, jx]; valid.append(v)
    r, d = cell_edges(broken, valid)
    s = F.avg_pool2d((speed * solid)[:, None], CELL)[:, 0]
    return torch.stack([r, d, s.clamp(-4, 4)], 1)
