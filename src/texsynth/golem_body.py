"""How golems move: one network that turns what a mind wants into the posture of the whole body, thirty times a second.

A mind does not pick a gesture from a list.  It says how much of each of twenty movements it wants at this moment (`WORDS`, a blend),
how large, how high, to which side and how open (`TONES`), and how fast its own rhythm runs (the phase `beat`, which it speeds
up and slows down).  The body network answers with a posture (`CHANNELS`): how the hips, the back and the head are held, where hands and feet
are to be, what the brows do.  The game bends knees and elbows by inverse kinematics so that they get there
(unreal/Village/Source/Village/Private/VillageGolemRig.cpp), and the mind moves both hands on top of it, to aim and to parry.

`perform` is the teacher: movements written down as formulas, for every kind of golem and for workers with their tools in a manner of their
own.  `Body` learns it, blends included; the game only has the network.

Centimetres and radians; X forward, Y right, Z up, from the ground between the feet, for a golem that stands 80 cm tall.
"""
import math

import torch

WORDS = ["ease", "hail", "talk", "heed", "laugh", "palms", "guard", "strike", "duck", "step", "whirl", "sit", "stoop", "bear", "cower", "point", "hug", "swing", "ponder", "cheer"]
EASE, HAIL, TALK, HEED, LAUGH, PALMS, GUARD, STRIKE, DUCK, STEP_, WHIRL, SIT, STOOP, BEAR, COWER, POINT, HUG, SWING, PONDER, CHEER = range(20)
NW = len(WORDS)
TONES = ["large", "side", "high", "open"]      # each -1 to 1
KINDS = 11
# hips x y z | pelvis, chest, head: yaw pitch roll each | how freely it looks about | each arm: x y z, how much, wrist | each leg: x y z, how much, pitch, yaw
# | hop | brows up left, right | frown | lids | haste
CHANNELS = 3 + 9 + 1 + 10 + 12 + 1 + 3 + 2
INPUTS = NW + 4 + 4 + 4 + 4 + 2 + 3 + 2 + KINDS + 1 + 3
HIDDEN = (192, 128)
SHOULDER, SHOULDER_Y, HIP, SIDE = 43.0, 17.9, 22.0, 7.4
UNIT = 20.0                                    # cm: lengths go into and out of the network in these
TOOL = [0, 0, 0, 1, 1, 1, 1, 0, 0, 2, 2]       # hammer, pickaxe, axe: what a worker of each kind uses on its own stuff
STRIKES = 1.5 * math.pi                        # where in its rhythm a tool comes down

# The manner of every kind:  size of its movements, stoop, sway, bounce, hands apart, how much both hands do the same, tilt of the head, crouch
MANNER = [
    [0.85, 0.06, 1.0, 0.7, 0.0, 0.2, 0.6, 0.6],      # old brick: a little bent, spare movements
    [1.00, 0.00, 1.0, 1.0, 1.0, 0.0, 0.2, 0.0],      # red brick: brisk, one hand after the other
    [0.75, -0.06, 0.5, 0.5, -1.5, 0.9, 1.0, -0.6],   # white brick: upright, neat, both hands alike
    [0.90, -0.08, 0.6, 0.4, 2.5, 1.0, 0.0, -0.5],    # sandstone: wide, stately
    [0.95, 0.08, 1.8, 1.3, 3.0, 0.6, 0.3, 2.0],      # field stone: heavy, rolls
    [0.80, 0.05, 1.3, 0.8, 1.5, 0.0, -0.3, 1.2],     # grey stone: gruff, one hand
    [1.05, 0.03, 0.7, 0.6, -0.5, 0.0, 1.2, 0.0],     # slate: sharp
    [1.20, 0.00, 1.3, 1.7, 1.0, 0.8, 1.0, 0.0],      # clay tile: skips
    [1.10, 0.05, 1.4, 1.2, -1.0, 1.0, 1.4, 0.8],     # plaster: soft, hands close to itself
    [1.25, 0.00, 0.9, 1.3, 2.0, 0.3, 0.5, 0.0],      # timber: a puppet, sweeping
    [1.10, 0.22, 1.2, 0.9, 1.0, 0.1, -1.2, 2.2],     # rotten wood: stooped, claws
]
STEPS = [0, 2, 5, 5, 2, 4, 4, 0, 1, 3, 1]      # which two dances a kind knows
WHIRLS = [2, 3, 0, 4, 1, 1, 3, 5, 5, 0, 4]


def ease(t):
    t = t.clamp(0, 1)
    return t * t * (3 - 2 * t)


def swing_of(beat):
    """How far a tool is raised (0 to 1) and how far it has come down (0 to 1) at a phase of the rhythm.  It goes up slowly and falls fast."""
    b = torch.remainder(beat, 2 * math.pi) / (2 * math.pi)
    up = ease((b - 0.05) / 0.45) * (1 - ease((b - 0.64) / 0.10))
    down = ease((b - 0.64) / 0.11) * (1 - ease((b - 0.84) / 0.18))
    return up, down


def jab_of(beat):
    """How far the left and the right fist are out."""
    s = beat.sin()
    f = lambda x: ease((x - 0.35) / 0.5)
    return f(s), f(-s)


class Posture:
    """Sums up what the movements ask for: angles add up, hands and feet go to the middle of where they are wanted."""

    def __init__(self, n, device):
        z = lambda *s: torch.zeros(n, *s, device=device)
        self.hips, self.turn = z(3), z(3, 3)
        self.free, self.hop, self.haste, self.lids, self.frown = z(), z(), z(), z(), z()
        self.brow = z(2)
        self.hand, self.much, self.wrist = z(2, 3), z(2), z(2)
        self.foot, self.placed, self.pitch, self.yaw = z(2, 3), z(2), z(2), z(2)

    def out(self):
        hand = self.hand / (self.much[..., None] + 1e-4)
        rest = torch.tensor([[2.0, -SHOULDER_Y - 3, 22.0], [2.0, SHOULDER_Y + 3, 22.0]], device=hand.device)
        k = (self.much / 0.05).clamp(0, 1)[..., None]
        hand = rest + (hand - rest) * k
        foot = self.foot / (self.placed[..., None] + 1e-4)
        stand = torch.tensor([[0.4, -SIDE, 0.0], [0.4, SIDE, 0.0]], device=hand.device)
        k2 = (self.placed / 0.05).clamp(0, 1)[..., None]
        foot = stand + (foot - stand) * k2
        w = self.wrist / (self.much + 1e-4) * k[..., 0]
        q = lambda x: x / (self.placed + 1e-4) * k2[..., 0]
        arm = torch.cat([hand / UNIT, self.much[..., None], w[..., None]], -1).flatten(1)
        leg = torch.cat([foot / UNIT, self.placed[..., None], q(self.pitch)[..., None], q(self.yaw)[..., None]], -1).flatten(1)
        return torch.cat([self.hips / UNIT, self.turn.flatten(1), self.free[:, None], arm, leg, self.hop[:, None] / UNIT, self.brow, self.frown[:, None], self.lids[:, None], self.haste[:, None]], -1)


def perform(words, tones, beat, music, breath, aim, seen, speed, turn, holds, tired, fear, kind, worker, self3):
    """The teacher.  words: n 20, not negative, about 1 in all.  beat: the phase of its own rhythm.  music: the phase of the common one (two beats round).
    aim: what it attends to (its middle), in cm; seen: whether there is anything.  kind: n (long).  worker: n (0 or 1)."""
    n, dev = words.shape[0], words.device
    M = torch.tensor(MANNER, device=dev)[kind]
    size, stoop, sway, bounce, wide, both, tilt, low = M.unbind(-1)
    # Nobody is quite like another of its kind.
    size = size * (1 + 0.12 * self3[:, 0])
    tilt = tilt + 0.5 * self3[:, 1]
    tool = torch.tensor(TOOL, device=dev)[kind]
    big, lean, high, open_ = tones.unbind(-1)
    amp = size * (1 + 0.45 * big)
    left = (0.5 - 0.5 * lean).clamp(0, 1)
    hand_of = [left, 1 - left]                 # how much each hand is meant
    P = Posture(n, dev)
    O, I = torch.zeros(n, device=dev), torch.ones(n, device=dev)
    S, C, S2, C2 = beat.sin(), beat.cos(), (2 * beat).sin(), (2 * beat).cos()
    sd, down = music.sin(), 0.5 - 0.5 * (2 * music).cos()       # to and fro once in two beats; up and down once in each
    slow = (0.5 * music).sin()
    far = aim[:, :2].norm(dim=-1).clamp(min=1.0)
    way = aim[:, :2] / far[:, None]            # towards what it attends to
    ahead = torch.stack([way[:, 0].clamp(min=0.3), way[:, 1].clamp(-0.9, 0.9)], -1)
    ahead = torch.where(seen[:, None] > 0.5, ahead / ahead.norm(dim=-1, keepdim=True), torch.tensor([1.0, 0.0], device=dev))
    across = torch.stack([-ahead[:, 1], ahead[:, 0]], -1)
    aim_z = torch.where(seen > 0.5, aim[:, 2].clamp(0, 110), 45 * I)

    def add(k, **q):
        w = words[:, k]
        for name, v in q.items():
            if name == "hips":
                P.hips += w[:, None] * torch.stack([x if torch.is_tensor(x) else x * I for x in v], -1)
            elif name in ("pelvis", "chest", "head"):
                P.turn[:, ("pelvis", "chest", "head").index(name)] += w[:, None] * torch.stack([x if torch.is_tensor(x) else x * I for x in v], -1)
            elif name == "brow":
                P.brow += w[:, None] * (torch.stack(v, -1) if isinstance(v, tuple) else (v if torch.is_tensor(v) else v * I)[:, None])
            else:
                getattr(P, name).add_(w * v)

    def hand(k, i, x, y, z, much=1.0, wrist=0.0):
        """y counts outwards from the middle, for either hand."""
        s = 1.0 if i else -1.0
        t = lambda a: a if torch.is_tensor(a) else a * I
        q = words[:, k] * t(much)
        P.hand[:, i] += q[:, None] * torch.stack([t(x), s * t(y), t(z)], -1)
        P.much[:, i] += q
        P.wrist[:, i] += q * t(wrist)

    def foot(k, i, x, y, z, pitch=0.0, yaw=0.0, much=1.0):
        s = 1.0 if i else -1.0
        t = lambda a: a if torch.is_tensor(a) else a * I
        q = words[:, k] * t(much)
        P.foot[:, i] += q[:, None] * torch.stack([t(x), s * t(y), t(z)], -1)
        P.placed[:, i] += q
        P.pitch[:, i] += q * t(pitch)
        P.yaw[:, i] += q * s * t(yaw)

    still = 1 - (speed / 0.35).clamp(0, 1)     # feet are only placed while it does not walk
    # ---- always: how it holds itself
    P.free += 1.0
    P.turn[:, 1, 1] -= stoop + 0.10 * tired
    P.hips[:, 2] -= 0.5 * low + 0.5
    P.turn[:, 1, 1] += 0.012 * breath.sin()
    P.lids += 1 - 0.38 * tired
    P.brow += (-0.35 * tired)[:, None]
    P.haste += 1.0
    SZ = SHOULDER

    # ---- ease: weight goes from one leg to the other; a hand on its hip, or both behind its back
    add(EASE, hips=(O, 1.1 * sway * lean + 0.5 * sway * S, O), pelvis=(O, O, -0.05 * sway * lean), head=(O, O, 0.05 * tilt * C), chest=(0.05 * S, O, 0.03 * lean))
    for i in range(2):
        s = 1.0 if i else -1.0
        hip = ease(open_ * 1.4 - 0.2) * hand_of[i]
        hand(EASE, i, 2.5, 15.0 + 0.3 * wide, SZ - 15.5, 0.95 * hip)
        back = ease(-open_ * 1.4 - 0.3)
        hand(EASE, i, -9.0, 8.5, SZ - 17.5, 0.95 * back)
    # ---- hail: a hand goes up and to and fro
    for i in range(2):
        up = (hand_of[i] + 0.8 * both).clamp(0, 1)
        up = ease(up * 1.6 - 0.3)
        w = S if i else -S
        hand(HAIL, i, 4 + 2 * open_, SHOULDER_Y + 10 + 0.8 * wide + 4.8 * amp * w, SZ + 14.5 + 3 * high - 1.5 * w.abs(), up, 0.2 + 0.25 * w)
    add(HAIL, chest=(O, 0.05 * I, -0.12 * lean * amp), head=(O, 0.05 * I, 0.16 * lean * (0.4 + 0.3 * tilt)), hips=(O, -1.4 * lean, O), brow=1.0, frown=-0.08, lids=0.1, hop=1.6 * (bounce - 0.6).clamp(min=0) * ease(big) * S.abs())
    # ---- talk: hands beat time to what it says, one after the other or together; it leans in for what matters
    for i in range(2):
        s = 1.0 if i else -1.0
        own = torch.where(both > 0.5, S, s * S)
        does = (0.35 + 0.65 * hand_of[i] + 0.6 * both).clamp(0, 1)
        hand(TALK, i, 14.5 + 4.0 * amp * own + 2 * open_, 11.5 + 0.8 * wide + 5.0 * open_.clamp(min=0) + 2.0 * C * s, SZ - 7.5 + 5.5 * high + 4.0 * amp * (own * 0.6 + 0.6 * C2), ease(does * 1.3), 0.45 + 0.35 * own + 0.4 * open_)
    add(TALK, chest=(0.10 * amp * S, -0.07 - 0.05 * high.abs() + 0.05 * C2, 0.04 * S), head=(0.06 * S, 0.09 * S2 * amp, 0.08 * tilt * C), hips=(0.8 * C, 0.8 * sway * S, 0.35 * bounce * C2), brow=0.4 + 0.6 * S2.clamp(min=0) * size, frown=0.10 * high)
    # ---- heed: listens, its head on one side, nods; a hand at its chin
    add(HEED, chest=(O, -0.09 * I, 0.05 * lean), head=(O, -0.02 + 0.13 * amp * S.clamp(min=-0.3), 0.12 * lean + 0.10 * tilt), hips=(1.0 * I, 1.2 * sway * lean, O), brow=0.5 + 0.3 * S, lids=0.05)
    for i in range(2):
        chin = ease(hand_of[i] * 1.8 - 0.6) * ease(0.6 + open_)
        hand(HEED, i, 15.5, 3.5, SZ + 3.5, 0.95 * chin, 0.2)
        hand(HEED, i, 14.5, 1.0, SZ - 14.0, 0.95 * ease(0.2 - open_) * (1 - chin))                              # else hands folded before its belly
    # ---- laugh: its whole body shakes, hands on its belly
    add(LAUGH, chest=(O, 0.16 + 0.10 * S2 * amp, 0.05 * S), head=(O, 0.22 + 0.07 * S2, 0.08 * S), hips=(-1.0 * I, O, -1.2 + 1.1 * bounce * S2), brow=0.9, frown=-0.12, lids=-0.72, haste=0.5)
    for i in range(2):
        hand(LAUGH, i, 14.0, 6.5 + 2 * open_, SZ - 13 + 1.6 * S2, 0.95, 0.2)
    # ---- palms: both hands up against another's
    push = 0.5 + 0.5 * S
    for i in range(2):
        s = 1.0 if i else -1.0
        d = torch.where(seen > 0.5, (0.5 * far).clamp(15, 32), 27 * I) - 2.6 - 8.5 * (1 - push)
        x, y = ahead[:, 0] * d + across[:, 0] * s * 7, ahead[:, 1] * d + across[:, 1] * s * 7
        hand(PALMS, i, x, s * y, SZ + 4 + 4 * high - 4 * (1 - push), 1.0, 0.55 + 0.7 * push)
    add(PALMS, chest=(O, 0.08 - 0.22 * push, O), hips=(2.2 * push, O, -0.8 * (1 - push)), brow=1.1, frown=-0.1, haste=0.5, hop=1.8 * push * bounce * ease(big))
    # ---- guard: fists up, knees bent, on the balls of its feet
    for i in range(2):
        s = 1.0 if i else -1.0
        hand(GUARD, i, 16.0 + 2.0 * s * lean + 1.0 * S * s, 7.0 + 3 * open_ + 0.4 * wide, SZ + 1.5 + 9.5 * high + 1.2 * S * s, 1.0, 0.35)
        foot(GUARD, i, 0.4 - 4.0 * s * torch.sign(lean + 1e-3), SIDE + 1.6, 1.0 * (S * s).clamp(min=0), -0.12, 0.10, 0.9 * still)
    add(GUARD, chest=(0.22 * lean, -0.17 * I, O), hips=(0.8 * I, 1.2 * S * sway, -3.0 + 0.8 * C2), head=(O, 0.04 * I, O), brow=-0.55, frown=0.30, lids=-0.12, haste=0.5)
    # ---- strike: left, right, straight or in an arc, high or low, from the hips
    jl, jr = jab_of(beat)
    for i, j, o in ((0, jl, jr), (1, jr, jl)):
        s = 1.0 if i else -1.0
        d = torch.where(seen > 0.5, (far - 9).clamp(24, 40), 36 * I)
        hook = open_.clamp(min=0) * 11 * (4 * j * (1 - j))
        x = 15.5 + (ahead[:, 0] * d - 15.5) * j + across[:, 0] * s * hook
        y = s * 7.5 + (ahead[:, 1] * d + s * 2.0 - s * 7.5) * j + across[:, 1] * s * hook
        hand(STRIKE, i, x, s * y, SZ + 1.0 + (torch.where(seen > 0.5, (aim_z - 42).clamp(-14, 14), O) + 9 * high) * j - 2.5 * (1 - j) * o, 1.0, 0.2 * (1 - j))
        foot(STRIKE, i, 0.4 + 4.5 * j - 2.0 * o, SIDE + 1.4, O, -0.20 * o, 0.08, 0.9 * still)
    add(STRIKE, chest=(0.50 * (jl - jr) * amp, -0.16 - 0.06 * (jl + jr), O), pelvis=(0.24 * (jl - jr), O, O), hips=(3.0 * (jl + jr) - 1.0, O, -2.4 * I), brow=-0.7, frown=0.40, lids=-0.2, haste=1.0)
    # ---- duck: down, and to one side
    for i in range(2):
        hand(DUCK, i, 14.5, 8.0, SZ - 3.0, 1.0, 0.3)
        foot(DUCK, i, 0.4, SIDE + 3.0, O, 0, 0.12, 0.9 * still)
    add(DUCK, chest=(0.15 * lean, -0.46 - 0.10 * big, -0.50 * lean), hips=(-3.0 * I, 5.5 * lean, -10.5 - 2.0 * big), head=(O, 0.02 * I, 0.18 * lean), brow=0.4, frown=0.15, lids=0.1, haste=0.9)

    # ---- the dances
    def dance(k, which, on):
        """`on`: 1 where this kind dances that one."""
        A = amp * on
        w = lambda i, x, y, z, m=1.0, r=0.0: hand(k, i, x, y, z, m * on, r)
        f = lambda i, x, y, z, p=0.0, r=0.0: foot(k, i, x, y, z, p, r, on * still)
        if which == 0:                         # jumps and throws its arms up
            add(k, hop=7.5 * down * A, chest=(0.40 * slow * A, 0.04 * on, O), head=(0.4 * slow * A, 0.16 * (down - 0.4) * A, O), hips=(O, O, -1.6 * (1 - down) * on))
            for i in range(2):
                w(i, 6 + 3 * down, SHOULDER_Y + 8.5 - 2 * down, SZ - 4 + 20 * down)
        elif which == 1:                       # arms out like wings, up on its toes, first one side and then the other
            add(k, chest=(0.30 * slow * A, O, -0.16 * sd * A), head=(O, 0.10 * on, 0.15 * sd * A), hips=(O, 2.0 * sd * A, 0.8 * down * on))
            for i in range(2):
                s = 1.0 if i else -1.0
                w(i, 3.0 * I, SHOULDER_Y + 15, SZ + 1 + 7 * s * sd)
                f(i, 0.4, SIDE - 1.0, 3.0 * (s * sd).clamp(min=0) * A, -0.38)
        elif which == 2:                       # rocks from foot to foot, its fists go up and down
            add(k, hips=(O, 4.4 * sd * A, -1.5 * on), pelvis=(O, O, -0.12 * sd * A), chest=(O, O, -0.20 * sd * A), head=(O, O, 0.15 * sd * A))
            for i in range(2):
                s = 1.0 if i else -1.0
                up = (-s * sd).clamp(min=0) * on
                w(i, 15.0, SHOULDER_Y - 4, SZ - 5 + 11.5 * s * sd)
                f(i, 0.5, SIDE + 1.5 + 3 * up, 5.8 * up, -0.2 * up, 0.42 * up)
        elif which == 3:                       # low on its heels, arms folded, and kicks
            add(k, hips=(O, O, (-6.0 + 2.0 * down) * on), chest=(O, 0.10 * on, O), head=(O, 0.10 * (1 - down) * on, O))
            for i in range(2):
                s = 1.0 if i else -1.0
                q = (s * sd).clamp(min=0) * on
                w(i, 14.5 + 2.4 * i, 1.5, SZ - 13 + 3.2 * i + 2 * down)
                f(i, -1 + 15.5 * q, SIDE - 0.3, 5.0 * q, 0.70 * q)
        elif which == 4:                       # by jerks
            j1, j2, j3 = torch.tanh(5 * sd), torch.tanh(5 * (music + 0.8).sin()), torch.tanh(5 * (0.5 * music).sin())
            add(k, chest=(0.36 * j1 * A, 0.06 * on, O), head=(0.62 * j2 * on, O, 0.18 * j3 * on), hips=(O, O, (-1.6 - 1.5 * j2) * on))
            for i in range(2):
                s = 1.0 if i else -1.0
                w(i, 12.0, SHOULDER_Y + 4, SZ + 1 + 12.5 * (j1 if i else -j3))
        else:                                  # twists, down and up again
            add(k, hips=(O, O, (-3.0 - 2.4 * slow) * on), pelvis=(0.50 * sd * A, 0.08 * on, O), chest=(-0.55 * sd * A, O, O), head=(-0.12 * sd * on, O, O))
            for i in range(2):
                s = 1.0 if i else -1.0
                w(i, 13 + 6 * s * sd * on, SHOULDER_Y - 1, SZ - 7 + 2 * down)
                f(i, 0.5 + 1.6 * s * sd * on, SIDE + 1.0, 0.0, -0.16, s * 0.45 * sd)
        add(k, brow=(0.7 + 0.4 * sd) * on, frown=-0.06 * on, lids=-0.15 * on, haste=0.4 * on, free=-0.8 * on)

    steps, whirls = torch.tensor(STEPS, device=dev)[kind], torch.tensor(WHIRLS, device=dev)[kind]
    for d in range(6):
        dance(STEP_, d, (steps == d).float())
        dance(WHIRL, d, (whirls == d).float())

    # ---- sit: down it plumps; hands on its knees, or propped up behind it
    propped = ease(open_ * 1.5 - 0.2)
    for i in range(2):
        s = 1.0 if i else -1.0
        tap = (S * (hand_of[i] > 0.5)).clamp(min=0) * ease(big)
        foot(SIT, i, 11.5 + 2 * propped, SIDE + 1.6, 0.6, 0.18 + 0.28 * tap, 0.18)
        hand(SIT, i, 7.0 * (1 - propped) - 15.0 * propped, (SIDE + 3.2) * (1 - propped) + 14.5 * propped, 12.0 * (1 - propped) + 5.0 * propped, 1.0, 0.35 * (1 - propped) - 0.5 * propped)
    add(SIT, hips=(-3.0 * I, O, -(HIP - 5.0) + 0.5 * low + 0.0 * I), pelvis=(O, 0.16 * I, O), chest=(O, 0.03 + stoop * 0.6 - 0.10 * tired + 0.16 * propped, 0.06 * lean + 0.03 * S), head=(O, -0.18 * tired, 0.05 * tilt), brow=-0.3, lids=-0.22 - 0.25 * tired)
    # ---- stoop: down on its knees, hands about what lies there
    reach = torch.where(seen > 0.5, far.clamp(13, 27), 21 * I)
    sz = torch.where(seen > 0.5, aim_z.clamp(3, 34), 6 * I)
    deep = ((30 - sz) / 25).clamp(0, 1)
    for i in range(2):
        s = 1.0 if i else -1.0
        x, y = ahead[:, 0] * reach + across[:, 0] * s * 9.5, ahead[:, 1] * reach + across[:, 1] * s * 9.5
        hand(STOOP, i, x, s * y, sz + 1.5, 1.0, 0.1)
    add(STOOP, hips=(-3.5 * deep, O, -9.0 * deep), pelvis=(O, -0.55 * deep, O), chest=(0.6 * torch.atan2(ahead[:, 1], ahead[:, 0]), -1.10 * deep - 0.1 + stoop, O), head=(0.8 * torch.atan2(ahead[:, 1], ahead[:, 0]), -0.75 * deep, O), brow=-0.3, frown=0.2, haste=0.6, free=-0.8)
    # ---- bear: a stone between its palms before its belly; held out when the movement is large
    out = ease(big * 1.4 - 0.2)
    for i in range(2):
        hand(BEAR, i, 16.5 + 9.0 * out, 9.8 + 0.3 * wide, SZ - 11.5 + 5.0 * out + 1.0 * high + 0.5 * S, 1.0, 0.25)
    add(BEAR, chest=(O, 0.10 - 0.30 * out + 0.6 * stoop, 0.03 * S * sway), hips=(1.4 * out, O, -0.8 * I), brow=-0.2 + 1.2 * out, frown=0.16 - 0.3 * out)
    # ---- cower: small, hands before its face
    for i in range(2):
        s = 1.0 if i else -1.0
        hand(COWER, i, 20.0, 6.0 + 3.5 * (S * s).clamp(min=0), SZ + 6.5 - 4.0 * (S * s).clamp(min=0), 1.0, 0.35)
    add(COWER, chest=(O, -0.30 * I, 0.06 * lean), hips=(-1.0 * I, 0.35 * (7 * beat).sin() * 0, -5.0 * I), head=(O, -0.08 * I, O), brow=0.8, frown=-0.42, lids=0.2, haste=0.4)
    # ---- point: there!
    for i in range(2):
        s = 1.0 if i else -1.0
        mine = ease(torch.sigmoid(7 * (s * ahead[:, 1] + 0.12 * lean)) * 1.6 - 0.3)
        x, y = ahead[:, 0] * 32 + across[:, 0] * s * 5, ahead[:, 1] * 32 + across[:, 1] * s * 5
        hand(POINT, i, x * (0.90 + 0.10 * S), s * y, SZ + ((aim_z - 40) * 0.35).clamp(-14, 16) + 1.5 * S, mine, 0.0)
        hand(POINT, i, 3.0, 15.0, SZ - 15.5, 0.8 * (1 - mine))
    add(POINT, chest=(0.35 * torch.atan2(ahead[:, 1], ahead[:, 0]), -0.10 * I, O), hips=(1.6 * I, O, O), brow=0.9 + 0.3 * S, frown=-0.05)
    # ---- hug: arms round another, a pat on its back
    for i in range(2):
        s = 1.0 if i else -1.0
        d = torch.where(seen > 0.5, (far - 2).clamp(18, 34), 26 * I)
        hand(HUG, i, d - 2 + 1.0 * i, 10.5 + 3 * open_.clamp(min=0) - 3.0 * (1 - high.abs()), SZ - 4 + 4 * high + (3.0 * S if i else -2.0 * I) * (0.4 + 0.6 * hand_of[i]), 1.0, 0.1)
    add(HUG, chest=(0.05 * S, -0.16 * I, 0.10 * lean), hips=(2.6 * I, 0.8 * S, O), head=(O, O, 0.22 * torch.sign(lean + 1e-3)), brow=0.5, frown=-0.25, lids=-0.62)
    # ---- swing: the tool goes up slowly and comes down hard
    up, hit = swing_of(beat)
    reach = torch.where(seen > 0.5, (far - 14).clamp(18, 34), 27 * I)
    az = aim_z.clamp(6, 75)
    for t in range(3):
        on = (tool == t).float()
        if t == 0:                             # a hammer: from the shoulder, at the height of what it hits; the left hand steadies
            hx, hy, hz = 9 - 9 * up + (reach - 9) * hit, 10 + 7 * up - 7 * hit, SZ - 6 + 21 * up + (az * 0.8 - SZ + 8) * hit
            lx, ly, lz = 14 + 5 * hit * 0 + 3 * up, 13 + 4 * up, SZ - 8 + 7 * up - 4 * hit
            wr = 0.35 + 0.35 * up - 1.15 * hit
            add(SWING, chest=((0.40 * up - 0.45 * hit) * on, (0.10 * up - 0.36 * hit) * on, O), pelvis=((0.15 * up - 0.18 * hit) * on, O, O), hips=((-1.5 * up + 4 * hit) * on, O, (-1.0 - 2.5 * hit) * on))
        elif t == 1:                           # a pickaxe: both hands, right over its head, and its whole back goes into it
            hx, hy, hz = 11 - 5 * up + (reach - 9) * hit, 6 + 5 * up - 4 * hit, SZ - 9 + 30 * up + (az * 0.7 - SZ + 10) * hit
            lx, ly, lz = 15 - 5 * up + (reach - 13) * hit, 6 + 5 * up - 4 * hit, SZ - 12 + 31 * up + (az * 0.7 - SZ + 14) * hit
            wr = 0.25 + 0.30 * up - 1.05 * hit
            add(SWING, chest=(O, (0.28 * up - 0.75 * hit) * on, O), pelvis=(O, (0.06 * up - 0.22 * hit) * on, O), hips=((-2.0 * up + 3 * hit) * on, O, (0.4 * up - 4.6 * hit) * on), hop=O)
        else:                                  # an axe: from the side, out of the hips
            hx, hy, hz = 11 - 9 * up + (reach - 9) * hit, 9 + 13 * up - 12 * hit, SZ - 12 + 6 * up + (az * 0.8 - SZ + 14) * hit
            lx, ly, lz = 14 - 2 * up + (reach - 13) * hit, 6 - 11 * up + 9 * hit, SZ - 13 + 5 * up + (az * 0.8 - SZ + 15) * hit
            wr = 0.05 - 0.25 * hit
            add(SWING, chest=((0.75 * up - 0.60 * hit) * on, (-0.08 - 0.16 * hit) * on, (0.05 * up) * on), pelvis=((0.35 * up - 0.30 * hit) * on, O, O), hips=((-1.0 + 3 * hit) * on, (2.0 * up - 1.5 * hit) * on, (-1.6 - 1.8 * hit) * on))
        hand(SWING, 1, hx, hy, hz, on, wr)
        hand(SWING, 0, lx, ly, lz, on, wr * 0.6)
    for i in range(2):
        s = 1.0 if i else -1.0
        foot(SWING, i, 0.4 - 4.5 * s * (0.6 + 0.4 * hit), SIDE + 2.0, O, -0.15 * hit * (1.0 if i else 0.0), 0.14, 0.9 * still)
    add(SWING, brow=-0.5 + 0.5 * up, frown=0.18 + 0.24 * hit, lids=-0.35 * hit, haste=1.3, free=-0.6)
    # ---- ponder: scratches its head, looks at its hands, turns the matter over
    for i in range(2):
        s = 1.0 if i else -1.0
        q = ease(hand_of[i] * 1.8 - 0.6)
        up_ = ease(0.5 + 1.2 * high)
        hand(PONDER, i, 3 + 1.5 * S2, 18.5, SZ + 19.5 + 1.4 * C2, q * up_)
        hand(PONDER, i, 18.0, 8.0, SZ - 4 + 1.8 * (beat + 1.6 * i).sin(), 1 - up_, 0.5 + 0.6 * (beat + 1.6 * i).sin())
    add(PONDER, head=(0.10 * S * (1 - high), -0.10 - 0.28 * ease(-high * 1.5), 0.20 * lean), chest=(O, -0.02 * I, 0.05 * lean), hips=(O, 1.6 * lean * sway, O), brow=(0.4 + 0.8 * hand_of[0], 0.4 + 0.8 * hand_of[1]), frown=0.08, lids=-0.15, free=-0.7)
    # ---- cheer: fists to the sky, up on its toes
    for i in range(2):
        s = 1.0 if i else -1.0
        hand(CHEER, i, 4.0, SHOULDER_Y + 5 + 0.6 * wide + 2 * open_, SZ + 13 + 6 * (S * (1.0 if i == 0 else 1 - 2 * both.clamp(0, 1) * 0)).abs(), 1.0, 0.1)
    add(CHEER, chest=(0.10 * C, 0.16 * I, O), head=(O, 0.18 * I, 0.05 * tilt * C), hop=4.5 * S.abs() * bounce * (0.6 + 0.4 * big), brow=1.2, frown=-0.12, lids=-0.25, haste=0.6)

    # ---- a worker carries itself otherwise: feet apart, chest out, and its tool over its right shoulder when it does not need it
    q = worker * (1 - words[:, SWING]).clamp(0, 1)
    P.hips[:, 2] -= 0.6 * worker
    P.turn[:, 1, 1] += 0.05 * worker
    busy = words[:, STOOP] + words[:, BEAR] + words[:, COWER] + words[:, HUG] * 0.6
    rest = q * (1 - busy).clamp(0, 1)
    keep = rest * 1.0
    # Its right hand holds the shaft; talking and waving is left to the other one.  Sitting, the tool stands between its knees; cheering, it goes up in the air.
    lift = words[:, CHEER] + words[:, HAIL] * 0.7
    x = 10.5 + 1.5 * lift + 4.0 * words[:, SIT]
    y = SHOULDER_Y - 4.5 + 4 * lift - 8.0 * words[:, SIT]
    z = SZ - 6.5 + 19 * lift - 14.5 * words[:, SIT] + 1.2 * words[:, TALK] * S
    fights = words[:, STRIKE] + words[:, GUARD] + words[:, DUCK] + words[:, PALMS]
    keep = keep * (1 - fights).clamp(0, 1)
    P.hand[:, 1] = P.hand[:, 1] * (1 - keep)[:, None] + keep[:, None] * torch.stack([x, y, z], -1)
    P.wrist[:, 1] = P.wrist[:, 1] * (1 - keep) + keep * (0.45 - 0.3 * lift)
    P.much[:, 1] = P.much[:, 1] * (1 - keep) + keep
    # ---- it runs: the arms go with the legs, not with what it says
    return P.out()


def senses(words, tones, beat, music, breath, aim, seen, speed, turn, holds, tired, fear, kind, worker, self3):
    """What the body network reads: the same, as numbers of about 1."""
    a = torch.cat([(aim / 50.0).clamp(-2, 2), torch.ones_like(seen)[:, None]], -1) * seen[:, None]
    return torch.cat([words, tones, torch.stack([beat.sin(), beat.cos(), (2 * beat).sin(), (2 * beat).cos(), music.sin(), music.cos(), (0.5 * music).sin(), (0.5 * music).cos()], -1), a,
                      torch.stack([speed / 1.4, turn / 3.0, holds, tired, fear, breath.sin(), breath.cos()], -1), torch.nn.functional.one_hot(kind, KINDS).float(), worker[:, None], self3], -1)


class Body(torch.nn.Module):
    def __init__(self):
        super().__init__()
        s = [INPUTS, *HIDDEN, CHANNELS]
        self.w = torch.nn.ParameterList(torch.nn.Parameter(torch.nn.init.xavier_uniform_(torch.empty(a, b))) for a, b in zip(s, s[1:]))
        self.b = torch.nn.ParameterList(torch.nn.Parameter(torch.zeros(b)) for b in s[1:])

    def forward(self, x):
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = x @ w + b
            if i + 1 < len(self.w):
                x = torch.tanh(x)
        return x


def moments(n, device, g=None):
    """Situations of every sort to learn from: mostly one movement or two, blended."""
    r = lambda *s: torch.rand(n, *s, device=device)
    logits = torch.zeros(n, NW, device=device)
    a, b = torch.randint(NW, (n,), device=device), torch.randint(NW, (n,), device=device)
    worker = (r() < 0.35).float()
    a = torch.where((a == SWING) & (worker == 0), torch.zeros_like(a), a)
    b = torch.where((b == SWING) & (worker == 0), torch.zeros_like(b), b)
    a = torch.where((worker > 0) & (r() < 0.25), torch.full_like(a, SWING), a)
    mix = torch.where(r() < 0.55, torch.zeros(n, device=device), r())
    w = torch.nn.functional.one_hot(a, NW) * (1 - mix)[:, None] + torch.nn.functional.one_hot(b, NW) * mix[:, None]
    few = torch.softmax(5 * torch.randn(n, NW, device=device) * r()[:, None], -1)
    few[:, SWING] *= worker
    few = few / few.sum(-1, keepdim=True)
    w = torch.where((r() < 0.2)[:, None], few, w)
    ang, far = (r() - 0.5) * 5.0 * r(), 15 + 90 * r() ** 1.5
    aim = torch.stack([far * ang.cos(), far * ang.sin(), torch.where(r() < 0.4, 2 + 14 * r(), 10 + 80 * r())], -1)
    seen = (r() < 0.85).float()
    speed = torch.where(r() < 0.55, torch.zeros(n, device=device), 1.6 * r())
    return dict(words=w, tones=(torch.randn(n, 4, device=device) * 0.6).clamp(-1, 1), beat=r() * 2 * math.pi, music=r() * 4 * math.pi, breath=r() * 2 * math.pi, aim=aim, seen=seen, speed=speed, turn=6 * r() - 3,
                holds=(w[:, BEAR] > 0.4).float(), tired=torch.where(r() < 0.7, torch.zeros(n, device=device), r()), fear=torch.where(r() < 0.7, torch.zeros(n, device=device), r()),
                kind=torch.randint(KINDS, (n,), device=device), worker=worker, self3=r(3) * 2 - 1)


def write_body(net, path):
    """What the game reads: 'GOLB', the sizes of the layers, then their numbers."""
    import numpy as np
    s = [INPUTS, *HIDDEN, CHANNELS]
    with open(path, "wb") as f:
        f.write(np.array([0x424C4F47, len(s), *s], dtype="<u4").tobytes())
        for w, b in zip(net.w, net.b):
            f.write(w.detach().cpu().numpy().astype("<f4").tobytes())
            f.write(b.detach().cpu().numpy().astype("<f4").tobytes())


def read_body(path):
    """The network out of the game's file."""
    import numpy as np
    raw = open(path, "rb").read()
    head = np.frombuffer(raw[:24], "<u4")
    assert head[0] == 0x424C4F47 and list(head[2:]) == [INPUTS, *HIDDEN, CHANNELS], "not a body network of this shape"
    x, at, net = torch.from_numpy(np.frombuffer(raw[24:], "<f4").copy()), 0, Body()
    for w, b in zip(net.w, net.b):
        for p in (w, b):
            p.data = x[at:at + p.numel()].view(p.shape).clone()
            at += p.numel()
    return net.requires_grad_(False)
