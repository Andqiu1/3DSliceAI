"""What a hammer blow does to a block: where its cracks start, how many there are and which way they run.

``texsynth.fracture`` finds the shape of one break when its plane is already
known.  This module answers the question before that.  It simulates a flat
section of the block, at right angles to the blow, from the moment the hammer
lands:

  the solid     a linear elastic plate in plane strain.  Waves travel through
                it and bounce off the edges of the piece.
  the blow      crushed stone under the hammer pushes outward.  It is a small
                hole with a pressure in it that rises and falls once.
  the cracks    a phase field d, 0 in sound material and 1 where it is broken
                (Bourdin, Francfort and Marigo 2000; Miehe et al. 2010).  It
                grows where the largest tensile stress stores more energy than
                a new crack costs, and it takes the stiffness away.
  the material  the cost of a crack differs from point to point, and for wood
                it also depends on the direction: splitting the fibres apart
                is cheap, cutting them is not.

Nothing here says how many cracks there are or where they go.  Both follow
from the pressure, the shape of the piece and the toughness.  Waves and
cracks move in steps small enough to follow (explicit time stepping), and
many blows run side by side on a GPU.

It is still a simplification: the section is the same all the way down, so a
crack goes straight through the block along the blow.

Lengths are in cells of the grid, the stiffness and the density are 1, and a
toughness of 1 is the mean of the material.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

POISSON = 0.2
WIDTH = 3.0                      # length scale of the phase field, in cells; finer, and cracks follow the grid
HOLE = 8.0                       # radius of the crushed stone under the hammer, in cells
RIM = 2.0                        # half the width of the soft rim of that hole
PULSE = 1400.0                   # how long the pressure lasts; a wave crosses 100 cells in about 95
DT = 0.6                         # time step
RELAX = 0.6                      # damping of the phase field's Jacobi steps


def _shapes(device):
    """Gradients of the four corner functions of a square cell at its 2 x 2 Gauss points: (4 points, x and y, 2, 2)."""
    g = 0.5 / math.sqrt(3.0)
    out = torch.zeros(4, 2, 2, 2, device=device)
    for p, (gy, gx) in enumerate([(0.5 - g, 0.5 - g), (0.5 - g, 0.5 + g), (0.5 + g, 0.5 - g), (0.5 + g, 0.5 + g)]):
        wy, wx = (1.0 - gy, gy), (1.0 - gx, gx)
        for j in range(2):
            for i in range(2):
                out[p, 0, j, i] = (-1.0, 1.0)[i] * wy[j]
                out[p, 1, j, i] = (-1.0, 1.0)[j] * wx[i]
    return out


@torch.no_grad()
def simulate_blow(toughness, solid, at, pressure, grain=None, time: float = 1800.0, hole: float = HOLE,
                  pulse: float = PULSE, record: int = 0):
    """Blows on a batch of sections.  Returns the damage (B, H, W), 0 in sound material and 1 in a crack.

    toughness   (B, H, W), what a crack costs per area in each cell, positive
    solid       (B, H, W) bool, the cells that belong to the piece
    at          (B, 2), x and y of the blow in cells
    pressure    (B,), the peak pressure
    grain       (B, 2) or None, the direction of the fibres in the section.
                Its length says how much dearer it is to cut them: crossing
                costs sqrt(1 + length squared) times as much as splitting
    record      keep this many pictures of the damage along the way as well
    """
    device = toughness.device
    batch, height, width = toughness.shape
    lam = POISSON / ((1.0 + POISSON) * (1.0 - 2.0 * POISSON))
    mu = 0.5 / (1.0 + POISSON)
    shape = _shapes(device)                                                  # (4, 2, 2, 2)
    # Strain from the displacement of the nodes: xx, yy and twice xy at four points of each cell.
    strain = torch.zeros(12, 2, 2, 2, device=device)
    strain[0::3, 0], strain[1::3, 1] = shape[:, 0], shape[:, 1]
    strain[2::3, 0], strain[2::3, 1] = shape[:, 1], shape[:, 0]
    slope = shape.reshape(8, 1, 2, 2)

    y = torch.arange(height, device=device) + 0.5
    x = torch.arange(width, device=device) + 0.5
    r2 = (x.view(1, 1, -1) - at[:, 0].view(-1, 1, 1)) ** 2 + (y.view(1, -1, 1) - at[:, 1].view(-1, 1, 1)) ** 2
    # The hole has a soft rim, so that its shape is round and not a staircase of cells that would steer the cracks.
    rim = ((hole + RIM - r2.sqrt()) / (2.0 * RIM)).clamp(0.0, 1.0)
    crushed = rim * rim * (3.0 - 2.0 * rim) * solid
    sound = solid.float() - crushed
    mass = F.avg_pool2d(F.pad(solid.float()[:, None], (1, 1, 1, 1)), 2, stride=1)      # (B, 1, H+1, W+1)
    held = F.avg_pool2d(F.pad(sound[:, None], (1, 1, 1, 1)), 2, stride=1)
    free = (held > 0).float()                                                          # nodes with sound material next to them
    per_mass = DT * free / mass.clamp(min=0.25)

    # The cost of a crack, at the nodes between four cells for the part that spreads it out.
    cost = toughness * sound + (1.0 - sound) * 1e-3
    between = F.avg_pool2d(cost[:, None], 2, stride=1) * WIDTH * 0.25                   # (B, 1, H-1, W-1), per Gauss point
    inside = F.avg_pool2d(solid.float()[:, None], 2, stride=1)
    between = between * (inside > 0.99)                                                # no flux through the outline
    g = torch.zeros(batch, 2, device=device) if grain is None else grain.to(device).float()
    strong = (g ** 2).sum(1)
    unit = g / strong.sqrt().clamp(min=1e-6).view(-1, 1)
    # A crack pays for its normal: a normal along the fibres means that it cuts them.
    axx, ayy, axy = [v.view(-1, 1, 1, 1) for v in (1.0 + strong * unit[:, 0] ** 2, 1.0 + strong * unit[:, 1] ** 2,
                                                   strong * unit[:, 0] * unit[:, 1])]
    square = shape.reshape(4, 2, 4)
    own = sum((axx * square[p, 0] ** 2 + ayy * square[p, 1] ** 2 + 2 * axy * square[p, 0] * square[p, 1]).view(batch, 4, 1, 1)
              for p in range(4))
    diag = F.conv_transpose2d(between * own, torch.eye(4, device=device).view(4, 1, 2, 2))[:, 0]
    local = cost / WIDTH

    u = torch.zeros(batch, 2, height + 1, width + 1, device=device)
    v = torch.zeros_like(u)
    d = torch.zeros(batch, height, width, device=device)
    most = torch.zeros_like(d)                                                         # largest driving energy so far
    push = crushed[:, None] * pressure.view(-1, 1, 1, 1)
    steps, frames = int(time / DT), []
    for step in range(steps):
        e = F.conv2d(u, strain)                                                        # (B, 12, H, W)
        e = e.view(batch, 4, 3, height, width)
        left = ((1.0 - d) ** 2 + 1e-4) * sound                                         # the stiffness that is left
        trace = e[:, :, 0] + e[:, :, 1]
        now = math.sin(math.pi * step * DT / pulse) ** 2 if step * DT < pulse else 0.0
        sx = left[:, None] * (lam * trace + 2 * mu * e[:, :, 0]) - push * now
        sy = left[:, None] * (lam * trace + 2 * mu * e[:, :, 1]) - push * now
        xy = left[:, None] * mu * e[:, :, 2]
        force = F.conv_transpose2d(torch.stack([sx, sy, xy], 2).view(batch, 12, height, width) * 0.25, strain)
        v = (v - per_mass * force) * 0.9995
        u = u + DT * v

        m = e.mean(1)                                                                  # the strain in the middle of a cell
        t = lam * (m[:, 0] + m[:, 1])
        a, b, c = t + 2 * mu * m[:, 0], t + 2 * mu * m[:, 1], mu * m[:, 2]
        pull = 0.5 * (a + b) + torch.sqrt((0.5 * (a - b)) ** 2 + c * c)                # the largest tensile stress
        most = torch.maximum(most, 0.5 * pull.clamp(min=0.0) ** 2 * sound)
        s = F.conv2d(d[:, None], slope).view(batch, 4, 2, height - 1, width - 1)
        flux = torch.stack([axx * s[:, :, 0] + axy * s[:, :, 1], axy * s[:, :, 0] + ayy * s[:, :, 1]], 2) * between[:, :, None]
        spread = F.conv_transpose2d(flux.view(batch, 8, height - 1, width - 1), slope)[:, 0]
        short = 2.0 * most * (1.0 - d) - local * d - spread
        d = (d + RELAX * short / (2.0 * most + local + diag)).clamp(0.0, 1.0)
        if record and (step + 1) % max(1, steps // record) == 0:
            frames.append(d.clone())
    return (d, frames) if record else d
