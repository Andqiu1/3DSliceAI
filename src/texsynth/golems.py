"""The minds of the golems, and the yard they learn in.

A golem has no list of things it can be doing.  Five times a second a small network of its own reads what it feels and sees
(`observe`) and answers with 45 plain numbers (`ACTION`): how to turn and walk, how much of each movement to make
(texsynth.golem_body), how fast its rhythm runs, where to put its hands beyond that, whom to attend to, and what to say how loudly.  What
comes of it follows from where hands and bodies are, twenty-five times a second (`Yard.act`):

    a fist that is fast when it meets a body is a blow, one that a hand is in the way of is parried, one that goes over a head was ducked;
    palms that meet half way have clapped; two slow hands on another's back are a hug;
    two hands about a stone have it, and hands that no longer hold it let it fall: on the heap, into another's hands, or anywhere;
    a tool that comes down on what is before it breaks it;
    what is said is understood if the other turns to the speaker, listens, and does not talk itself.

So sparring, conversations, dancing and working together are not states: they are what networks have found out that they like, each for
its own temperament (`TRAITS`, and for workers `WORKER_TRAITS`).  They are trained together by scripts/train/train_golems.py.

The game applies the same rules (unreal/Village/Source/Village/Private/VillageGolemMind.cpp), and tests/test_golems.py checks that both
come to the same: change them together.

The ground is in metres, hands and heights in centimetres, angles in radians, time in seconds.
"""
import math

import torch

from .golem_body import (BEAR, CHEER, COWER, DUCK, EASE, GUARD, HAIL, HEED, HUG, LAUGH, NW, PALMS, POINT, PONDER, SIT, STEP_, STOOP, STRIKE, STRIKES, SWING, TALK, WHIRL, Body, senses)

KINDS = ["old_brick", "red_brick", "white_brick", "sandstone", "field_stone", "grey_stone", "slate", "clay_tile", "plaster", "timber", "rotten_wood"]
EACH, EACH_WORKER = 8, 4                       # networks of every kind, and for the workers of every kind
COUNT = len(KINDS) * (EACH + EACH_WORKER)      # first all golems, kind by kind, then all workers
STEP, SUB = 0.2, 5                             # seconds between two decisions, and how often bodies move in between
SEES, HEARS = 8.0, 3.5
NEAR = 3                                       # how many others it minds at once
FEELERS = [-1.57, -0.8, -0.35, 0.0, 0.35, 0.8, 1.57]
FEELS = 2.0
BODY = 0.17                                    # its radius,
APART = 0.46                                   # and how near two of them come
FACTS = 3                                      # what it can know and tell: where a stone lies, where it is dangerous, where a worker's stuff is
# turn, walk | movements | tones | tempo | both hands x y z | whom to attend to: three others, the person, a stone, the heap, its rock | loud, which fact 3
ACTION = 2 + NW + 4 + 1 + 6 + 7 + 1 + FACTS + 1
SELF, OTHER, PLAYER = 2 + 5 + 2 + 1 + NW + 4 + 1 + 6 + 2 + 1, 6 + 2 + NW + 6 + 9, 8
INPUTS = SELF + NEAR * OTHER + PLAYER + 4 + 3 + 5 + 3 + len(FEELERS) + 3 + 4 * FACTS + 7
HIDDEN = (192, 128)

TRAIT_NAMES = ["company", "play", "work", "rest", "mischief", "wander", "people", "fear"]
TRAITS = {
    "old_brick":   [1.0, 0.5, 1.2, 0.6, 0.1, 0.4, 0.8, 0.8],     # steady, neighbourly
    "red_brick":   [0.9, 0.8, 1.6, 0.2, 0.2, 0.5, 0.7, 0.6],     # always at work
    "white_brick": [1.4, 0.8, 0.5, 0.4, 0.0, 0.5, 1.2, 1.0],     # polite, talks to everyone
    "sandstone":   [0.8, 0.5, 0.7, 1.0, 0.0, 0.3, 0.8, 0.5],     # calm and dignified
    "field_stone": [0.5, 0.6, 0.9, 1.5, 0.1, 0.3, 0.4, 0.3],     # slow, likes to sit
    "grey_stone":  [0.5, 1.0, 1.1, 0.7, 0.4, 0.9, 0.5, 0.3],     # gruff: a boxer
    "slate":       [0.7, 0.9, 0.4, 0.3, 0.6, 1.5, 0.6, 0.9],     # quick and curious
    "clay_tile":   [1.0, 1.6, 0.3, 0.3, 0.3, 0.7, 0.8, 0.9],     # a dancer
    "plaster":     [1.3, 0.7, 0.3, 0.8, 0.0, 0.3, 1.4, 1.6],     # soft and timid, stays close
    "timber":      [1.0, 1.4, 0.7, 0.3, 0.4, 1.0, 1.0, 0.7],     # playful
    "rotten_wood": [0.6, 0.9, 0.3, 1.0, 1.2, 0.8, 0.4, 0.6],     # a rascal
}
WORKER_TRAITS = [0.6, 0.35, 3.0, 0.5, 0.0, 0.15, 0.4, 0.5]


def traits(device="cpu", seed=7):
    """The temperament of every network: its kind's, a little different in each.  Workers live for their work."""
    g = torch.Generator().manual_seed(seed)
    t = torch.tensor([TRAITS[k] for k in KINDS])
    w = 0.35 * t + 0.65 * torch.tensor(WORKER_TRAITS)
    w[:, 2] = WORKER_TRAITS[2]
    t = torch.cat([t.repeat_interleave(EACH, 0), w.repeat_interleave(EACH_WORKER, 0)])
    return (t * torch.exp(0.25 * torch.randn(t.shape, generator=g))).to(device)


def kind_of(which):
    """Of a network: which stuff it is for, and whether it is a worker's."""
    n = len(KINDS) * EACH
    worker = which >= n
    return torch.where(worker, (which - n) // EACH_WORKER, which // EACH), worker


def rel(p, h, q):
    """Where q lies as seen from p, looking along h: distance, and the cosine and sine of its bearing."""
    d = q - p
    far = d.norm(dim=-1)
    a = torch.atan2(d[..., 1], d[..., 0]) - h
    return far, a.cos(), a.sin()


def near_of(far):
    return torch.where(far < SEES, 1.0 / (1.0 + far), torch.zeros_like(far))


def turned(v, h):
    c, s = h.cos(), h.sin()
    return torch.stack([v[..., 0] * c - v[..., 1] * s, v[..., 0] * s + v[..., 1] * c, *v[..., 2:].unbind(-1)], -1)


REST = [[2.0, -20.9, 22.0], [2.0, 20.9, 22.0]]        # where its hands hang


class Yard:
    """Many yards at once, each with some golems, loose stones, a heap to put them on, a person and things in the way."""

    def __init__(self, worlds, golems=6, stones=5, posts=6, half=5.5, device="cpu", body=None):
        self.W, self.N, self.M, self.half, self.device = worlds, golems, posts, half, device
        self.shared, self.K = stones, stones + 2 * golems
        self.blur = 0.25                       # how far off, in m, the places are that it is told
        self.body = body if body is not None else Body().to(device)
        z = lambda *s: torch.zeros(worlds, *s, device=device)
        N = golems
        self.kind, self.worker = z(N).long(), z(N).bool()
        self.p, self.h, self.v = z(N, 2), z(N), z(N)
        self.turn, self.want = z(N), z(N)
        self.need = z(N, 5)                    # energy, company, play, wander, fear
        self.joy, self.bored = z(N), z(N)
        self.hold = z(N).long() - 1            # which stone
        self.words, self.asks = z(N, NW), z(N, NW)          # how much it does of each movement, and wants to
        self.tones, self.tasks = z(N, 4), z(N, 4)
        self.beat, self.tempo = z(N), z(N) + 1
        self.shift = z(N, 2, 3)                # of both hands, cm
        self.hand, self.fast = z(N, 2, 3), z(N, 2, 3)       # in the world: metres are of no use here, so cm from the middle of the yard; and their speed
        self.palm = z(N, 2, 3)                 # the same about itself
        self.idle = z(N, 2)                    # seconds until a hand can strike again
        self.eye = z(N).long()                 # which of the seven it attends to
        self.others = z(N, NEAR).long()
        self.loud, self.fact = z(N), z(N).long()
        self.heard = z(N, N)                   # how far what i says has come through to j
        self.know, self.known = z(N, FACTS, 2), z(N, FACTS)  # places, and how fresh (1 to 0)
        self.stun = z(N)
        self.fond, self.met, self.asked = z(N, N), z(N, N), z(N, N)
        self.fived, self.bout, self.held = z(N, N), z(N, N), z(N, N)      # seconds until palms count again; how much they have sparred; how long i has held j
        self.fond_you, self.met_you = z(N), z(N)
        self.mean = z(N, 2)
        self.stone, self.high, self.taken = z(self.K, 2), z(self.K) + 5, z(self.K).bool()
        self.owner = torch.cat([torch.full((stones,), -1, device=device), torch.arange(N, device=device).repeat_interleave(2)])
        self.heap = z(2)
        self.rock, self.rock_high, self.whole = z(N, 2), z(N) + 20, z(N)
        self.post, self.wide = z(posts, 2), z(posts)
        self.you, self.look, self.goal, self.pause, self.swing, self.your_v = z(2), z(), z(2), z(), z(), z()
        self.bad, self.bad_left = z(2), z()
        self.music, self.age, self.life = z(), z(), z() + 120
        self.me = torch.eye(N, dtype=torch.bool, device=device)[None]
        self.reset(torch.ones(worlds, dtype=torch.bool, device=device))

    def spot(self, *shape, k=0.92):
        return (torch.rand(*shape, 2, device=self.device) * 2 - 1) * self.half * k

    def reset(self, w):
        n = int(w.sum())
        if not n:
            return
        N, dev = self.N, self.device
        r = lambda *s: torch.rand(n, *s, device=dev)
        self.p[w], self.h[w] = self.spot(n, N), r(N) * 2 * math.pi - math.pi
        for t in (self.v, self.turn, self.want, self.stun, self.met, self.asked, self.met_you, self.fived, self.bout, self.held, self.heard, self.joy, self.shift, self.fast, self.idle, self.loud, self.known, self.tones, self.tasks, self.words, self.asks):
            t[w] = 0
        self.words[w, :, EASE] = self.asks[w, :, EASE] = 1
        self.eye[w], self.fact[w], self.hold[w] = 0, 0, -1
        self.beat[w], self.tempo[w], self.music[w] = r(N) * 2 * math.pi, 1.0, r() * 4 * math.pi
        self.need[w] = r(N, 5) * torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0], device=dev)
        # In the village a golem lives on and on.  Some begin as one is that has not rested for long, for whoever never gets there does not learn the way out.
        spent = r(N, 1) < 0.2
        self.need[w] = torch.where(spent, r(N, 5) * torch.tensor([0.1, 0.2, 0.2, 1.0, 0.0], device=dev) + torch.tensor([0.0, 0.8, 0.8, 0.0, 0.0], device=dev), self.need[w])
        self.bored[w] = r(N)
        self.fond[w], self.fond_you[w] = r(N, N), r(N)
        self.mean[w] = self.p[w]
        self.palm[w] = torch.tensor(REST, device=dev)
        self.hand[w] = self.world(self.p, self.h, self.palm)[w]
        self.stone[w], self.heap[w] = self.spot(n, self.K), self.spot(n)
        self.high[w] = 3 + 9 * r(self.K)
        self.taken[w] = r(self.K) < torch.where(self.owner < 0, 0.25, 0.75)
        self.rock[w], self.rock_high[w], self.whole[w] = self.spot(n, N), 5 + 55 * r(N), (1 + 3 * r(N)).floor()
        self.post[w], self.wide[w] = self.spot(n, self.M), torch.where(r(self.M) < 0.6, 0.15 + 0.75 * r(self.M), torch.full((n, self.M), -9.0, device=dev))
        self.you[w], self.goal[w], self.look[w] = self.spot(n), self.spot(n), r() * 6.28
        self.pause[w], self.swing[w], self.bad_left[w] = 0, 0, 0
        self.age[w], self.life[w] = 0, 60 + 360 * r()

    @staticmethod
    def world(p, h, palm):
        """Hands from about a golem to the yard, in cm."""
        q = turned(palm, h[..., None])
        return torch.cat([q[..., :2] + 100 * p[..., None, :], q[..., 2:]], -1)

    # ---- what a golem feels and sees

    def lies(self):
        """The nearest stone each could take: how far, and which."""
        d = (self.p[:, :, None] - self.stone[:, None]).norm(dim=-1)
        o = self.owner[None, None]
        mine = torch.where(self.worker[..., None], o == torch.arange(self.N, device=self.device)[None, :, None], o < 0)
        return d.masked_fill(self.taken[:, None] | ~mine, 1e9).min(-1)

    def aims(self):
        """The seven it can attend to: where they are (m), how high (cm), and whether they are there."""
        W, N = self.W, self.N
        sd, k = self.lies()
        there = torch.cat([(self.p[:, :, None] - self.p[:, None]).norm(dim=-1).gather(2, self.others) < SEES,
                           torch.stack([(self.you[:, None] - self.p).norm(dim=-1) < SEES, sd < SEES, (self.heap[:, None] - self.p).norm(dim=-1) < SEES, self.worker], -1)], -1)
        others = self.p[:, None].expand(W, N, N, 2).gather(2, self.others[..., None].expand(W, N, NEAR, 2))
        stone = self.stone.gather(1, k[..., None].expand(W, N, 2))
        where = torch.cat([others, torch.stack([self.you[:, None].expand(W, N, 2), stone, self.heap[:, None].expand(W, N, 2), self.rock], 2)], 2)
        high = torch.stack([torch.full((W, N), 46.0, device=self.device)] * NEAR + [torch.full((W, N), 110.0, device=self.device), self.high.gather(1, k), torch.full((W, N), 10.0, device=self.device), self.rock_high], -1)
        return where, high, there

    def observe(self):
        W, N = self.W, self.N
        far, c, s = rel(self.p[:, :, None], self.h[:, :, None], self.p[:, None])                       # how i sees j
        d, j = far.masked_fill(self.me, 1e9).topk(NEAR, -1, largest=False)
        self.others = j
        g = lambda t: t[:, None].expand(W, N, N, *t.shape[2:]).gather(2, j.view(W, N, NEAR, *[1] * (t.dim() - 2)).expand(W, N, NEAR, *t.shape[2:]))      # of the other
        ij = lambda t: t.gather(2, j)                                                                  # between the two
        ji = lambda t: t.transpose(1, 2).gather(2, j)
        fear = self.need[..., 4]
        me = torch.cat([torch.stack([self.v / 1.4, self.turn / 3.0], -1), self.need, torch.stack([self.joy, self.bored, (self.hold >= 0).float()], -1), self.words,
                        torch.stack([self.beat.sin(), self.beat.cos(), self.music.sin()[:, None].expand(W, N), self.music.cos()[:, None].expand(W, N), (self.stun > 0).float()], -1),
                        self.palm.flatten(2) / 50, torch.stack([self.heard.amax(-1), self.heard.amax(1), self.worker.float()], -1)], -1)
        seen = (d < SEES).float()
        lacks = self.lacks()                                                                           # W N N FACTS
        hands = turned(g(self.hand) - torch.cat([100 * self.p, torch.zeros(W, N, 1, device=self.device)], -1)[:, :, None, None], -self.h[:, :, None, None])
        hands = (hands / 50).clamp(-2, 2) * (d < 1.5).float()[..., None, None]
        other = torch.cat([torch.stack([seen, near_of(d), ij(c), ij(s), ji(c), ji(s), g(self.v) / 1.4, g((self.hold >= 0).float())], -1), g(self.words), hands.flatten(3),
                           torch.stack([ij(self.fond), (ij(self.met) <= 0).float(), (ji(self.asked) > 0).float(), g(self.loud), g(fear), g(self.worker.float()), (ij(self.fived) <= 0).float(),
                                        lacks.any(-1).float().gather(2, j), ij(self.bout)], -1)], -1) * seen[..., None]
        yd, yc, ys = rel(self.p, self.h, self.you[:, None])
        mine = (torch.atan2(*(self.p - self.you[:, None]).flip(-1).unbind(-1)) - self.look[:, None]).cos()
        you = torch.stack([near_of(yd), yc, ys, self.your_v[:, None].expand(W, N) / 3.0, mine, (self.swing[:, None] > 0).float().expand(W, N), self.fond_you, (self.met_you <= 0).float()], -1) * (yd < SEES).float()[..., None]

        def place(q, there, any_far=False):
            f, c, s = rel(self.p, self.h, q)
            n = 1 / (1 + f) if any_far else near_of(f)
            return torch.stack([n, c, s], -1) * (there & (any_far | (f < SEES))).float()[..., None]
        sd, k = self.lies()
        lies = (sd < SEES)
        st = torch.cat([place(self.stone.gather(1, k[..., None].expand(W, N, 2)), lies), (self.high.gather(1, k) / 50 * lies)[..., None]], -1)
        yes = torch.ones_like(lies)
        hp = place(self.heap[:, None].expand(W, N, 2), yes)
        rock = torch.cat([place(self.rock, self.worker, True), (self.rock_high / 50 * self.worker)[..., None], self.worker.float()[..., None]], -1)
        bad = place(self.bad[:, None].expand(W, N, 2), (self.bad_left[:, None] > 0).expand(W, N))
        md, mc, ms = rel(self.p, self.h, self.mean)
        md = md.clamp(max=3.0) / 3.0
        facts = [torch.cat([(self.known[:, :, f])[..., None], place(self.know[:, :, f], self.known[:, :, f] > 0, True)], -1) for f in range(FACTS)]
        return torch.cat([me, other.flatten(2), you, st, hp, rock, bad, self.feel(), torch.stack([md, mc * md, ms * md], -1), *facts, torch.nn.functional.one_hot(self.eye, 7).float()], -1)

    def lacks(self):
        """Whether i knows something that j does not: W N N FACTS."""
        a, b = self.known[:, :, None], self.known[:, None]
        away = (self.know[:, :, None] - self.know[:, None]).norm(dim=-1) > 1.5
        return (a > 0.15) & ((b < 0.15) | (away & (a > b + 0.1))) & ~self.me[..., None]

    def feel(self):
        """How near things in the way are, along a few directions: 1 touching, 0 none within reach."""
        a = self.h[..., None] + torch.tensor(FEELERS, device=self.device)
        w = torch.stack([a.cos(), a.sin()], -1)                                                        # W N F 2
        p = self.p[:, :, None]
        t = torch.where(w.abs() > 1e-6, (torch.sign(w) * self.half - p) / w, torch.full_like(w, 1e9)).amin(-1)
        d = self.post[:, None, None] - p[..., None, :]                                                 # W N F M 2
        along = (d * w[..., None, :]).sum(-1)
        aside = d.pow(2).sum(-1) - along.pow(2)
        r = self.wide[:, None, None].clamp(min=0)
        hit = along - (r * r - aside).clamp(min=0).sqrt()
        hit = torch.where((aside < r * r) & (along > 0) & (self.wide[:, None, None] > 0), hit, torch.full_like(hit, 1e9)).amin(-1)
        return 1.0 - torch.minimum(t, hit).clamp(0, FEELS) / FEELS

    # ---- what happens

    def decide(self, a):
        """Takes over what the networks want: a is W N ACTION."""
        q = a.split([2, NW, 4, 1, 6, 7, 1, FACTS, 1], -1)
        self.want_turn = 3.2 * torch.tanh(q[0][..., 0])
        self.want = 1.5 * torch.tanh(q[0][..., 1]).clamp(min=0)
        logits = 4.0 * q[1]
        logits = torch.cat([logits[..., :SWING], torch.where(self.worker, logits[..., SWING], torch.full_like(self.v, -50.0))[..., None], logits[..., SWING + 1:]], -1)
        self.asks = torch.softmax(logits, -1)
        self.tasks = torch.tanh(q[2])
        self.tempo = 0.35 + 1.75 * torch.sigmoid(1.5 * q[3][..., 0])
        self.shift = 9.0 * torch.tanh(q[4]).view(self.W, self.N, 2, 3)
        there = self.aims()[2]
        self.eye = q[5].masked_fill(~there, -1e9).argmax(-1)
        self.loud = torch.tanh(q[6][..., 0]).clamp(min=0)
        self.fact = (q[7] + 0.0).masked_fill(self.known <= 0.15, -1e9).argmax(-1)

    def move(self, dt):
        """Bodies and hands, a twenty-fifth of a second later."""
        W, N, dev = self.W, self.N, self.device
        self.words = self.words + (self.asks - self.words) * (1 - math.exp(-dt / 0.13))
        self.tones = self.tones + (self.tasks - self.tones) * (1 - math.exp(-dt / 0.18))
        was = self.beat
        self.beat = self.beat + 2 * math.pi * self.tempo * (1 - 0.5 * self.words[..., SWING]) * dt
        lands = (was < STRIKES) & (self.beat >= STRIKES)
        self.beat = torch.where(self.beat >= 2 * math.pi, self.beat - 2 * math.pi, self.beat)
        self.music = torch.remainder(self.music + math.pi * dt / 0.48, 4 * math.pi)
        # Walking.  Whoever dances, sits, stoops or fights goes slowly or not at all.
        w = self.words
        ties = (w[..., SIT] + w[..., STOOP] + w[..., SWING] + w[..., STEP_] + w[..., WHIRL] + w[..., HUG] + 0.6 * (w[..., STRIKE] + w[..., GUARD] + w[..., DUCK] + w[..., COWER]) + 0.35 * (w[..., PALMS] + w[..., HAIL])).clamp(0, 1)
        can = (1 - ties) * (self.stun <= 0).float() * (1 - 0.35 * (self.hold >= 0).float()) * (0.45 + 0.55 * (self.need[..., 0] > 0.08).float())
        self.v = self.v + (self.want * can - self.v) * (1 - math.exp(-dt / 0.16))
        turn = self.want_turn * (self.stun <= 0).float() * (1 - 0.9 * w[..., SIT])
        self.turn = self.turn + (turn - self.turn) * (1 - math.exp(-dt / 0.08))
        self.h = torch.remainder(self.h + self.turn * dt + math.pi, 2 * math.pi) - math.pi
        go = self.p + torch.stack([self.h.cos(), self.h.sin()], -1) * (self.v * dt)[..., None]
        p = go.clamp(-self.half + BODY, self.half - BODY)
        d = p[:, :, None] - self.post[:, None]
        l = d.norm(dim=-1).clamp(min=1e-3)
        p = p + (d / l[..., None] * (self.wide[:, None] + BODY - l).clamp(min=0)[..., None]).sum(2)
        d = p[:, :, None] - p[:, None]
        l = d.norm(dim=-1).clamp(min=1e-3)
        p = p + 0.5 * (d / l[..., None] * ((APART - l).clamp(min=0) * ~self.me)[..., None]).sum(2)
        bumped = (p - go).norm(dim=-1) > 0.004
        walked = (p - self.p).norm(dim=-1).clamp(max=0.1)
        self.p = p
        self.reach(dt)
        return lands, bumped, walked

    def reach(self, dt):
        """Where its hands are: where the body network puts them, moved by the mind, as far as its arms go."""
        W, N = self.W, self.N
        where, high, there = self.aims()
        e = self.eye[..., None]
        at = where.gather(2, e[..., None].expand(W, N, 1, 2))[:, :, 0]
        seen = there.gather(2, e)[..., 0].float()
        d = turned(100 * (at - self.p), -self.h)
        aim = torch.cat([d, high.gather(2, e)], -1)
        f = lambda t: t.reshape(W * N, *t.shape[2:])
        z = torch.zeros(W * N, device=self.device)
        out = self.body(senses(f(self.words), f(self.tones), f(self.beat), self.music[:, None].expand(W, N).reshape(-1), z, f(aim), f(seen), f(self.v), f(self.turn), f((self.hold >= 0).float()), z, f(self.need[..., 4]), f(self.kind),
                               f(self.worker.float()), torch.zeros(W * N, 3, device=self.device))).view(W, N, -1)
        self.pose = out
        hips, yaw, pitch = 20 * out[..., :3], out[..., 6], out[..., 7]
        arm = out[..., 13:23].view(W, N, 2, 5)
        much = arm[..., 3:4].clamp(0, 1)
        rest = torch.tensor(REST, device=self.device)
        to = rest + (20 * arm[..., :3] + self.shift - rest) * much
        side = torch.tensor([-17.9, 17.9], device=self.device)
        lean = -14.4 * pitch.sin()
        sh = torch.stack([hips[..., 0:1] + lean[..., None] * yaw.cos()[..., None] - side * yaw.sin()[..., None], hips[..., 1:2] + lean[..., None] * yaw.sin()[..., None] + side * yaw.cos()[..., None],
                          (28.6 + hips[..., 2:3] + 14.4 * pitch.cos()[..., None]).expand(W, N, 2)], -1)
        q = to - sh
        l = q.norm(dim=-1, keepdim=True).clamp(min=1e-3)
        to = sh + q * (21.0 / l).clamp(max=1)
        self.palm = self.palm + (to - self.palm) * (1 - math.exp(-dt / 0.05))
        now = self.world(self.p, self.h, self.palm)
        self.fast = (now - self.hand) / dt
        self.hand = now

    def act(self, a):
        """One decision and what comes of it.  Gives, for every pair or golem, how often each thing happened."""
        W, N, dev = self.W, self.N, self.device
        dt = STEP / SUB
        self.decide(a)
        pair, one = lambda: torch.zeros(W, N, N, device=dev), lambda: torch.zeros(W, N, device=dev)
        E = dict(hit=pair(), rude=pair(), parry=pair(), duck=pair(), five=pair(), hug=pair(), gave=pair(), grabbed=one(), heaped=one(), lost=one(), blow=one(), broke=one(), hurt=pair(), bump=one(), walk=one(), smack=one())
        i_ = torch.arange(N, device=dev)
        for _ in range(SUB):
            lands, bumped, walked = self.move(dt)
            E["bump"] += bumped.float() / SUB
            E["walk"] += walked
            self.idle = (self.idle - dt).clamp(min=0)
            self.stun = (self.stun - dt).clamp(min=0)
            w = self.words
            ready = (w[..., GUARD] + w[..., STRIKE] + w[..., DUCK]) > 0.4
            # Hands against bodies.  hand: W N 2 3 of i; body: a post from the hips to the head of j.
            low = w[..., DUCK] > 0.5                                                                   # its head is lower then, and to the side: only a low blow still finds it
            top = torch.where(low, 44.0, 74.0)
            H, F = self.hand[:, :, None], self.fast[:, :, None]                                        # W N 1 2 3
            P = 100 * self.p[:, None, :, None]                                                         # W 1 N 1 2
            to = P - H[..., :2]
            far = to.norm(dim=-1).clamp(min=1e-3)                                                      # W N N 2
            close = (F[..., :2] * to).sum(-1) / far                                                    # cm/s towards it
            z = H[..., 2]
            here = (far < 22.0) & (z > 18) & ~self.me[..., None]
            hard = (close > 75.0) & (w[..., STRIKE] > 0.35)[:, :, None, None] & (self.idle[:, :, None] <= 0) & (self.stun[:, :, None, None] <= 0)
            under = here & hard & (z >= top[:, None, :, None]) & (z < 80)
            on = here & hard & (z < top[:, None, :, None])
            # Is a hand of the other in the way of it?
            gap = (self.hand[:, :, None, :, None] - self.hand[:, None, :, None]).norm(dim=-1)           # W N N 2 2: hand a of i, hand b of j
            own = (self.palm[..., 0] > 9)[:, None, :, None]                                             # held before itself
            shield = ((gap < 11.0) & own).any(-1) & (w[..., GUARD] > 0.3)[:, None, :, None]
            parried = on & shield
            hit = on & ~shield
            hits = hit.any(-1)
            some = (parried | hit | under)
            self.idle = torch.where(some.any(2), torch.full_like(self.idle, 0.3), self.idle)
            E["hit"] += (hits & ready[:, None]).float()
            E["rude"] += (hits & ~ready[:, None]).float()
            E["parry"] += (parried.any(-1) & ~hits).float()
            E["duck"] += (under.any(-1) & ~hits).float()
            push = (self.p[:, None] - self.p[:, :, None])
            push = push / push.norm(dim=-1, keepdim=True).clamp(min=0.1)
            self.p = self.p + (0.07 * push * hits[..., None]).sum(1).clamp(-0.1, 0.1)
            self.stun = torch.where(hits.any(1), torch.full_like(self.stun, 0.45), self.stun)
            yd = (100 * self.you[:, None, None] - self.hand[..., :2]).norm(dim=-1)
            yv = (self.fast[..., :2] * (100 * self.you[:, None, None] - self.hand[..., :2])).sum(-1) / yd.clamp(min=1e-3)
            E["smack"] += ((yd < 28) & (yv > 75) & (w[..., STRIKE] > 0.35)[..., None]).any(-1).float()
            # Palms that meet half way.
            ahead = self.palm[..., 0] > 17
            rush = ((self.fast[:, :, None, :, None] - self.fast[:, None, :, None]) * (self.hand[:, None, :, None] - self.hand[:, :, None, :, None])).sum(-1) / gap.clamp(min=1e-3)
            open_ = (w[..., PALMS] > 0.4)
            both = open_[:, :, None] & open_[:, None]
            five = ((gap < 10.0) & (rush > 12.0) & ahead[:, :, None, :, None] & ahead[:, None, :, None]).any(-1).any(-1) & both & (self.fived <= 0) & ~self.me
            five = five | five.transpose(1, 2)
            E["five"] += five.float()
            self.fived = torch.where(five, torch.full_like(self.fived, 25.0), self.fived)
            # Two slow hands on another's back.
            slow = (self.fast[..., :2].norm(dim=-1) < 60)[:, :, None]
            holds = ((far < 26.0) & slow & (z > 18) & (z < 74)).all(-1) & (w[..., HUG] > 0.4)[:, :, None] & ~self.me
            self.held = torch.where(holds, self.held + dt, torch.zeros_like(self.held))
            hug = holds & (self.held >= 0.58) & (self.held < 0.58 + dt)
            E["hug"] += hug.float()
            # Stones: two hands about one have it.
            mid = self.hand.mean(2)
            sd, k = self.lies()
            st = torch.cat([100 * self.stone.gather(1, k[..., None].expand(W, N, 2)), self.high.gather(1, k)[..., None]], -1)
            q = self.hand - st[:, :, None]
            about = ((q[..., :2].norm(dim=-1) < 21) & (q[..., 2].abs() < 13)).all(-1) & (sd < 1e8)
            grabs = about & (self.hold < 0) & (w[..., STOOP] > 0.35)
            rank = torch.where(grabs, N - i_.float()[None], torch.zeros(W, N, device=dev))              # the first of them gets it
            prio = torch.zeros(W, self.K, device=dev).scatter_reduce(1, k, rank, "amax")
            grabs = grabs & (prio.gather(1, k) == rank)
            self.taken = self.taken | (torch.zeros(W, self.K, device=dev).scatter_add(1, k, grabs.float()) > 0)
            self.hold = torch.where(grabs & ~self.worker, k, self.hold)                                # what a worker takes goes into the bank
            E["grabbed"] += grabs.float()
            # Hands that no longer hold it let go.
            lets = (self.hold >= 0) & ~grabs & (w[..., BEAR] + w[..., STOOP] < 0.35)
            t = (mid[:, :, None] - mid[:, None]).norm(dim=-1)
            offers = lets[:, :, None] & (self.hold[:, None] < 0) & (t < 24) & (self.palm.mean(2)[..., 0] > 12)[:, None] & ((w[..., BEAR] + w[..., STOOP]) > 0.35)[:, None] & ~self.worker[:, None] & ~self.me
            first = offers & (offers.float().cumsum(-1) == 1) & (offers.float().cumsum(1) == 1)
            gives, gets = first.any(-1), first.any(1)
            E["gave"] += first.float()
            what = (first.long() * (self.hold[:, :, None] + 1)).sum(1) - 1
            home = (mid[..., :2] - 100 * self.heap[:, None]).norm(dim=-1) < 75
            heaps = lets & ~gives & home
            falls = lets & ~gives & ~home
            E["heaped"] += heaps.float()
            E["lost"] += falls.float()
            which = self.hold.clamp(min=0)
            drop = torch.zeros(W, self.K, device=dev).scatter_add(1, which, falls.float()) > 0
            spot = torch.zeros(W, self.K, 2, device=dev).scatter_add(1, which[..., None].expand(W, N, 2), mid[..., :2] / 100 * falls[..., None])
            self.stone = torch.where(drop[..., None], spot, self.stone)
            self.high = torch.where(drop, torch.full_like(self.high, 5.0), self.high)
            self.taken = self.taken & ~drop
            self.hold = torch.where(lets, torch.full_like(self.hold, -1), self.hold)
            self.hold = torch.where(gets, what, self.hold)
            # A tool comes down.
            blow = lands & self.worker & (w[..., SWING] > 0.5) & (self.stun <= 0)
            rd, rc, _ = rel(self.p, self.h, self.rock)
            good = blow & (rd > 0.2) & (rd < 0.78) & (rc > 0.85)
            E["blow"] += good.float()
            self.whole = self.whole - good.float()
            broke = good & (self.whole <= 0)
            E["broke"] += broke.float()
            self.crumble(broke)
            d, c, _ = rel(self.p[:, :, None], self.h[:, :, None], self.p[:, None])
            E["hurt"] += (blow[:, :, None] & (d < 0.75) & (c > 0.8) & ~self.me).float()
        return E

    def crumble(self, broke):
        """What was struck often enough lies about in pieces, and there is another one elsewhere."""
        W, N, dev = self.W, self.N, self.device
        b = broke.repeat_interleave(2, 1)
        bits = self.rock.repeat_interleave(2, 1) + 0.45 * (torch.rand(W, 2 * N, 2, device=dev) * 2 - 1)
        S = self.shared
        self.stone = torch.cat([self.stone[:, :S], torch.where(b[..., None], bits.clamp(-self.half + 0.2, self.half - 0.2), self.stone[:, S:])], 1)
        self.taken = torch.cat([self.taken[:, :S], self.taken[:, S:] & ~b], 1)
        self.high = torch.cat([self.high[:, :S], torch.where(b, 3 + 6 * torch.rand(W, 2 * N, device=dev), self.high[:, S:])], 1)
        self.rock = torch.where(broke[..., None], self.spot(W, N), self.rock)
        self.rock_high = torch.where(broke, 5 + 55 * torch.rand(W, N, device=dev), self.rock_high)
        self.whole = torch.where(broke, 1 + (3 * torch.rand(W, N, device=dev)).floor(), self.whole)

    def talk(self):
        """What comes through of what is said, and what the others then know.  W N N: i tells j; and how loudly to no purpose."""
        w = self.words
        d, c, _ = rel(self.p[:, :, None], self.h[:, :, None], self.p[:, None])
        d = d.masked_fill(self.me, 1e9)
        told = (self.eye[..., None] < NEAR) & (self.others.gather(2, self.eye.clamp(max=NEAR - 1)[..., None]) == torch.arange(self.N, device=self.device)[None, None])
        says = self.loud * (0.35 + 0.65 * (w[..., TALK] + w[..., POINT]).clamp(max=1)) * (self.known.gather(2, self.fact[..., None])[..., 0] > 0.15)
        near = (d < HEARS).float() * (1.15 - d / HEARS).clamp(0, 1)
        voices = (self.loud[:, :, None] * near).sum(1)                                                 # what j hears of all of them
        noise = (voices[:, None] - self.loud[:, :, None] * near).clamp(min=0) + 1.2 * self.loud[:, None]
        ears = (c.transpose(1, 2) > 0.3).float() * (0.3 + 0.7 * w[..., HEED])[:, None]
        new = self.lacks().gather(3, self.fact[:, :, None, None].expand(self.W, self.N, self.N, 1))[..., 0]
        clear = says[:, :, None] * near * ears * (1 - noise).clamp(min=0) * told * new
        self.heard = torch.where(clear > 0.02, self.heard + STEP * clear, (self.heard - STEP * 0.4).clamp(min=0))
        got = self.heard >= 0.35
        best = got & (got.float().cumsum(1) == 1)                                                      # one at a time
        self.heard = torch.where(got, torch.zeros_like(self.heard), self.heard)
        return best, clear

    def learn(self, told):
        """j now knows what i has told it, about."""
        any_, i = told.float().max(1)                                                                  # of j: who told it
        W, N = self.W, self.N
        f = self.fact.gather(1, i)
        place = self.know[torch.arange(W, device=self.device)[:, None], i, f] + self.blur * torch.randn(W, N, 2, device=self.device)
        fresh = self.known[torch.arange(W, device=self.device)[:, None], i, f] - 0.05
        m = torch.nn.functional.one_hot(f, FACTS).bool() & (any_ > 0)[..., None]
        self.know = torch.where(m[..., None], place[:, :, None], self.know)
        self.known = torch.where(m, fresh[..., None], self.known)

    def notice(self):
        """What it sees for itself it knows: a stone, a danger, a rock that a worker could break."""
        W, N = self.W, self.N
        self.known = (self.known - STEP / 45).clamp(min=0)
        d = (self.p[:, :, None] - self.stone[:, None, :self.shared]).norm(dim=-1).masked_fill(self.taken[:, None, :self.shared], 1e9)
        a, k = d.min(-1)
        r = (self.p[:, :, None] - self.rock[:, None]).norm(dim=-1).masked_fill(~self.worker[:, None], 1e9)
        b, q = r.min(-1)
        see = torch.stack([a < 3.0, ((self.bad_left[:, None] > 0) & ((self.p - self.bad[:, None]).norm(dim=-1) < 5.0)) | ((self.swing[:, None] > 0) & ((self.p - self.you[:, None]).norm(dim=-1) < 4.0)), b < 3.0], -1)
        bad = torch.where((self.bad_left > 0)[:, None, None], self.bad[:, None].expand(W, N, 2), self.you[:, None].expand(W, N, 2))
        at = torch.stack([self.stone.gather(1, k[..., None].expand(W, N, 2)), bad, self.rock.gather(1, q[..., None].expand(W, N, 2))], 2)
        self.know = torch.where(see[..., None], at, self.know)
        self.known = torch.where(see, torch.ones_like(self.known), self.known)

    def worth(self, T):
        """How far along its work is.  What it gains on the way is paid at once."""
        sd, _ = self.lies()
        hd = (self.p - self.heap[:, None]).norm(dim=-1)
        rd = (self.p - self.rock).norm(dim=-1)
        carries = 2.0 * T["work"] * torch.where(self.hold >= 0, 1.0 + 1.6 / (1.0 + 0.5 * hd), 0.9 / (1.0 + sd))
        digs = T["work"] * torch.where(sd < 3.0, 1.0 + 1.0 / (1.0 + sd), 1.0 / (1.0 + 0.5 * rd))
        return torch.where(self.worker, digs, carries)

    def step(self, a, traits):
        """One decision of every golem.  traits: W N 8.  Gives the reward of each, and counts of what happened."""
        W, N, dev = self.W, self.N, self.device
        T = dict(zip(TRAIT_NAMES, traits.unbind(-1)))
        r = torch.zeros(W, N, device=dev)
        before = self.worth(T)
        w0, turn0 = self.asks, self.turn
        E = self.act(a)
        w = self.words
        e, soc, play, wander, fear = self.need.unbind(-1)
        d, c, _ = rel(self.p[:, :, None], self.h[:, :, None], self.p[:, None])
        d = d.masked_fill(self.me, 1e9)
        ahead = c > 0.6
        both = ahead & ahead.transpose(1, 2)
        like = 0.6 + 0.8 * self.fond
        fun = 0.15 + 1.2 * play
        yd, yc, _ = rel(self.p, self.h, self.you[:, None])
        for t in (self.met, self.asked, self.met_you, self.fived):
            t.sub_(STEP).clamp_(min=0)
        joy = torch.zeros_like(r)

        # ---- Sparring: to strike and to be ready for it.  Whoever is not ready is hurt.
        stance = w[..., GUARD] + w[..., STRIKE] + w[..., DUCK]
        ready = stance > 0.4
        spar = ready[:, :, None] & ready[:, None] & both & (d < 0.9)
        hit, parry, duck, rude = E["hit"], E["parry"], E["duck"], E["rude"]
        thrown = (hit + parry + duck)
        r += T["play"] * fun * (1.3 * hit.sum(-1) + 0.35 * parry.sum(-1) + 0.15 * duck.sum(-1))
        r += T["play"] * fun * (2.2 * parry.sum(1) + 4.0 * duck.sum(1)) - 0.25 * hit.sum(1)
        r += STEP * T["play"] * fun * 2.6 * spar.any(-1).float()
        play = (play - 0.05 * (thrown.sum(-1) + thrown.sum(1)) - STEP * 0.03 * spar.any(-1).float()).clamp(min=0)
        self.bout = (self.bout + 0.12 * (thrown + thrown.transpose(1, 2))).clamp(max=1) * (1 - STEP / 25)
        r += rude.sum(-1) * (3.0 * (T["mischief"] - 0.55) * fun) - rude.sum(1) * 1.2
        fear = (fear + 0.5 * rude.sum(1)).clamp(max=1)
        play = (play - 0.25 * rude.sum(-1)).clamp(min=0)
        joy += 0.25 * (hit + parry + duck).sum(1) + 0.2 * thrown.sum(-1)
        r -= 1.5 * E["smack"]

        # ---- Waving: whoever sees it may wave back.
        hails = (w[..., HAIL] > 0.45)[:, :, None] & (d < 4.5) & ahead
        answer = hails & (self.asked.transpose(1, 2) > 0) & (self.met <= 0)
        greeted = answer | answer.transpose(1, 2)
        self.asked = torch.where(hails & (c.transpose(1, 2) > 0.0), torch.full_like(self.asked, 3.0), self.asked)
        r += 1.8 * T["company"] * (greeted * like).sum(-1) * (0.2 + 1.2 * soc)
        self.met = torch.where(greeted, torch.full_like(self.met, 60.0), self.met)
        self.asked = torch.where(greeted, torch.zeros_like(self.asked), self.asked)
        soc = (soc - 0.25 * greeted.any(-1).float()).clamp(min=0)
        # ---- Palms.
        five = E["five"].clamp(max=1)
        up = (w[..., PALMS] > 0.4)
        r += 4.5 * (0.5 * T["company"] + 0.7 * T["play"]) * (five * like * (1 + 2.0 * self.bout)).sum(-1) * fun
        r += STEP * 1.2 * (0.5 * T["company"] + 0.7 * T["play"]) * (up[:, :, None] & up[:, None] & both & (d < 0.75) & (self.fived <= 0)).any(-1).float() * fun
        play = (play - 0.25 * five.amax(-1)).clamp(min=0)
        joy += 0.8 * five.amax(-1)
        # ---- An embrace, for a friend, after a fight, or for one who is afraid.
        hug = E["hug"]
        scared = self.need[..., 4]
        r += 7.0 * T["company"] * (hug * (like - 0.35) * (0.3 + soc[..., None] + 2.0 * self.bout + 1.5 * scared[:, None])).sum(-1)
        r += 1.5 * T["company"] * (hug * (like.transpose(1, 2) - 0.75)).sum(1) * (0.4 + soc)
        r += STEP * 1.2 * T["company"] * ((w[..., HUG] > 0.4)[:, :, None] & both & (d < 0.6) & (self.held < 0.7)).any(-1).float() * (0.2 + soc)
        soc = (soc - 0.25 * hug.amax(-1) - 0.25 * hug.amax(1)).clamp(min=0)
        fear = (fear - 0.5 * hug.amax(1)).clamp(min=0)
        joy += 0.3 * (hug.amax(-1) + hug.amax(1))
        self.bout = self.bout * (1 - torch.maximum(five, torch.maximum(hug, hug.transpose(1, 2)).clamp(max=1)))
        # ---- Dancing, better together.
        dance = w[..., STEP_] + w[..., WHIRL]
        dancing = dance > 0.5
        with_ = (dancing[:, None] & (d < 3.0)).float().sum(-1).clamp(max=3)
        r += STEP * T["play"] * dancing * (play * (0.6 + 0.9 * with_) - 0.15)
        play = (play - STEP * 0.07 * dancing * (1 + with_)).clamp(min=0)
        # ---- Sitting gives strength back; beside a friend it is company too.
        sitting = w[..., SIT] > 0.5
        beside = (sitting[:, None] & (d < 1.6)).float().sum(-1).clamp(max=2)
        r += STEP * T["rest"] * sitting * ((1 - e) * 1.0 - 0.18 + 0.4 * soc * beside)
        soc = (soc - STEP * 0.03 * sitting * beside).clamp(min=0)
        # ---- Conversations: to tell what the other does not know, and to be told.
        told, clear = self.talk()
        got = told.any(1)
        r += 2.2 * T["company"] * (told * like).sum(-1) * (0.25 + 1.2 * soc) + 1.8 * (0.6 * T["company"] + 0.6 * T["wander"]) * got.float() * (0.4 + soc)
        r += STEP * 1.2 * T["company"] * (0.25 + soc) * (clear.amax(-1) + 0.8 * clear.amax(1))
        soc = (soc - 0.12 * told.any(-1).float() - 0.12 * got.float()).clamp(min=0)
        self.learn(told)
        joy += 0.1 * got.float()
        speaks = self.loud > 0.15
        r -= STEP * 0.25 * self.loud * (clear.amax(-1) <= 0.02).float()
        # ---- Stones.
        r += T["work"] * 7.0 * E["heaped"] - 0.4 * E["lost"]
        warm = E["gave"] * (self.fived <= 0)
        r += 4.5 * T["company"] * warm.sum(-1) * (0.2 + 1.2 * soc) + 2.5 * T["company"] * warm.sum(1)
        r += (E["gave"].sum(-1) - E["gave"].sum(1)) * T["work"] * 3.4                  # it is not work lost
        gave = E["gave"].amax(-1) + E["gave"].amax(1)
        self.fived = torch.where((warm + warm.transpose(1, 2)) > 0, torch.full_like(self.fived, 25.0), self.fived)
        soc = (soc - 0.3 * gave).clamp(min=0)
        # ---- A worker's work: blows, better in turn with another's; and its pieces.
        swings = (w[..., SWING] > 0.5) & self.worker
        r += 0.8 * T["work"] * E["blow"] + 1.0 * T["work"] * E["broke"] + 1.6 * T["work"] * E["grabbed"] * self.worker.float()
        mates = swings[:, :, None] & swings[:, None] & (d < 2.5)
        apart = 0.5 - 0.5 * (self.beat[:, :, None] - self.beat[:, None]).cos()
        r += STEP * 0.5 * T["work"] * (mates * apart).amax(-1) * 0.4
        r -= 2.0 * E["hurt"].sum(-1) + 1.0 * E["hurt"].sum(1)
        fear = (fear + 0.4 * E["hurt"].sum(1)).clamp(max=1)
        rd, rc, _ = rel(self.p, self.h, self.rock)
        at_rock = self.worker & (rd < 0.8) & (rd > 0.2) & (rc > 0.8)
        r += STEP * 0.35 * T["work"] * (at_rock & swings).float()

        for x, much in ((greeted.float(), 0.3), (five, 0.35), ((E["gave"] + E["gave"].transpose(1, 2)), 0.3), (told.float() + told.float().transpose(1, 2), 0.12), (hug, 0.3), (thrown + thrown.transpose(1, 2), 0.02)):
            self.fond = self.fond + much * x.clamp(max=1) * (1 - self.fond)
        self.fond = (self.fond - 0.4 * rude.transpose(1, 2) - 0.2 * E["hurt"].transpose(1, 2)).clamp(0, 1)

        # ---- The person: to wave at, to stay near, to keep clear of while they swing a tool.
        hail = (w[..., HAIL] > 0.45) & (yd < 5.0) & (yc > 0.6) & (self.met_you <= 0)
        r += 1.6 * T["people"] * hail.float()
        self.met_you = torch.where(hail, torch.full_like(self.met_you, 30.0), self.met_you)
        swinging = self.swing[:, None] > 0
        follow = ((yd > 1.0) & (yd < 3.2) & (yc > 0.3) & ~swinging & ~self.worker).float()
        r += STEP * 0.42 * T["people"] * follow * (0.3 + self.fond_you) * (0.25 + soc)
        soc = (soc - STEP * 0.02 * follow).clamp(min=0)
        r -= STEP * 0.8 * (yd < 0.6).float()
        risk = (swinging & (yd < 2.4)) | ((self.bad_left[:, None] > 0) & ((self.p - self.bad[:, None]).norm(dim=-1) < 1.5))
        fear = torch.where(risk, (fear + STEP * 2.5).clamp(max=1), (fear - STEP * 0.25).clamp(min=0))
        r -= STEP * (0.8 + 2.2 * T["fear"]) * risk.float()

        # ---- What it shows.  A movement that means nothing where it is made costs a little; joy and fear want to be shown, and boredom to be passed.
        self.joy = (self.joy * (1 - STEP / 2.0) + joy).clamp(0, 1)
        near1 = d < 1.0
        lacks = self.lacks().any(-1)
        spoken = ((self.loud[:, :, None] > 0.15) & (d < HEARS) & (c.transpose(1, 2) > 0.3)).any(1)
        want_you = (yd < 5.0) & (self.met_you <= 0)
        sd, _ = self.lies()
        holding = self.hold >= 0
        folk = (near1 & ahead).any(-1)
        idle = torch.zeros(W, N, NW, device=dev)
        idle[..., HAIL] = (~(((d < 4.5) & (self.met <= 0)).any(-1) | want_you)).float()
        idle[..., TALK] = (~speaks).float()
        idle[..., HEED] = 0.6 * (~spoken).float() + 0.6 * (spoken & speaks).float()
        idle[..., LAUGH] = (self.joy < 0.2).float()
        idle[..., PALMS] = (~(folk & (self.fived <= 0).any(-1))).float()
        idle[..., GUARD] = idle[..., STRIKE] = idle[..., DUCK] = 1.2 * (~(ready[:, None] & (d < 1.3)).any(-1)).float() * (1 - 0.5 * (folk & (play > 0.4)).float())
        idle[..., STEP_] = idle[..., WHIRL] = 0.3 * (play < 0.15).float()
        idle[..., SIT] = 0.5 * (e > 0.85).float()
        idle[..., STOOP] = ((sd > 0.7) | (holding & ~self.worker)).float()
        idle[..., BEAR] = (~holding & ~(holding[:, None] & (d < 1.0)).any(-1)).float()
        idle[..., COWER] = (fear < 0.25).float()
        idle[..., POINT] = (~(speaks & lacks.any(-1))).float()
        idle[..., HUG] = (~folk).float()
        idle[..., SWING] = 2.0 * (~at_rock).float()
        idle[..., PONDER] = 0.3 * (self.bored < 0.15).float()
        idle[..., CHEER] = (self.joy < 0.15).float()
        r -= STEP * 0.45 * (idle * w).sum(-1)
        r += STEP * 1.1 * self.joy * (w[..., LAUGH] + w[..., CHEER]) + STEP * 1.2 * fear * w[..., COWER] + STEP * 0.4 * self.bored * w[..., PONDER]
        self.bored = (self.bored + STEP * (0.03 - 0.25 * w[..., PONDER] - 0.05 * (1 - w[..., EASE]))).clamp(0, 1)
        r -= 0.03 * (self.asks - w0).abs().sum(-1) + 0.012 * (self.turn - turn0).abs() + 0.012 * (self.turn.abs() > 2).float() + 0.0006 * self.shift.abs().sum((-1, -2)) / 9
        r -= STEP * 0.7 * E["bump"]
        # It looks where it goes, and at whom it is busy with.
        r += 0.985 * self.worth(T) - before

        # New places: as far from where it has been of late as it likes.
        lead = (self.p - self.mean).norm(dim=-1).clamp(max=3.0) / 3.0
        r += STEP * 1.3 * T["wander"] * wander * lead * (1 - 0.8 * (dancing | sitting).float())
        wander = (wander + STEP * (0.02 - 0.09 * lead)).clamp(0, 1)
        self.mean = self.mean + (self.p - self.mean) * STEP / 9.0

        hard = dance + w[..., STRIKE] + 0.6 * w[..., SWING] + 0.5 * w[..., CHEER]
        e = (e - STEP * (0.004 + 0.014 * self.v + 0.018 * hard) + STEP * 0.12 * sitting).clamp(0, 1)
        r -= STEP * 0.7 * (e < 0.1).float() * (1 - sitting.float())
        soc = (soc + STEP * 0.022).clamp(max=1)
        play = (play + STEP * 0.022).clamp(max=1)
        r -= STEP * (0.05 * T["company"] * soc + 0.05 * T["play"] * play)
        self.need = torch.stack([e, soc, play, wander, fear], -1)
        self.notice()
        self.live()
        count = dict(greet=greeted.float().sum(-1), told=told.float().sum(-1), five=five.sum(-1), hug=hug.sum(-1), hit=hit.sum(-1), parry=parry.sum(1), duck=duck.sum(1), rude=rude.sum(-1), spar=spar.any(-1).float() * STEP,
                     dance=dancing.float() * STEP, together=(dancing & (with_ > 0)).float() * STEP, sit=sitting.float() * STEP, lift=E["grabbed"], heap=E["heaped"], drop=E["lost"], give=E["gave"].sum(-1), blow=E["blow"], broke=E["broke"], hurt=E["hurt"].sum(-1),
                     hail=hail.float(), follow=follow * STEP, risk=risk.float() * STEP, cower=(w[..., COWER] > 0.5).float() * STEP, talk=speaks.float() * STEP, overtalk=(speaks & spoken).float() * STEP, heed=(w[..., HEED] > 0.5).float() * STEP,
                     laugh=(w[..., LAUGH] + w[..., CHEER] > 0.5).float() * STEP, ponder=(w[..., PONDER] > 0.5).float() * STEP, ease=(w[..., EASE] > 0.5).float() * STEP, bump=E["bump"] * STEP, walk=E["walk"])
        return r, count

    def live(self):
        """The person walks about, stands, swings a tool now and then; stones turn up; now and then something is about to fall somewhere."""
        dev, W = self.device, self.W
        S = self.shared
        fresh = self.taken[:, :S] & (torch.rand(W, S, device=dev) < 0.02) & ~(self.hold[:, :, None] == torch.arange(S, device=dev)[None, None]).any(1)
        self.stone = torch.cat([torch.where(fresh[..., None], self.spot(W, S), self.stone[:, :S]), self.stone[:, S:]], 1)
        self.taken = torch.cat([self.taken[:, :S] & ~fresh, self.taken[:, S:]], 1)
        to = self.goal - self.you
        d = to.norm(dim=-1)
        there = d < 0.3
        self.pause = torch.where(there & (self.pause <= 0), torch.rand(W, device=dev) * 9, self.pause - STEP)
        new = there & (self.pause <= 0.2)
        self.goal = torch.where(new[:, None], self.spot(W), self.goal)
        go = (self.pause <= 0).float() * torch.where(there, 0.0, 1.0)
        self.your_v = 1.6 * go * (self.swing <= 0).float()
        self.you = self.you + to / d.clamp(min=1e-3)[:, None] * (self.your_v * STEP)[:, None]
        self.look = torch.where(self.your_v > 0, torch.atan2(to[:, 1], to[:, 0]), self.look + STEP * 1.5 * (torch.rand(W, device=dev) - 0.5))
        starts = torch.rand(W, device=dev) < STEP / 30
        self.swing = torch.where(starts, 1.5 + 5 * torch.rand(W, device=dev), (self.swing - STEP).clamp(min=0))
        falls = torch.rand(W, device=dev) < STEP / 40
        self.bad_left = torch.where(falls, torch.full((W,), 2.0, device=dev), (self.bad_left - STEP).clamp(min=0))
        some = self.p[torch.arange(W, device=dev), torch.randint(self.N, (W,), device=dev)] + 0.6 * torch.randn(W, 2, device=dev)
        self.bad = torch.where(falls[:, None], some, self.bad)
        self.age += STEP
        self.reset(self.age > self.life)


class Minds(torch.nn.Module):
    """`count` networks of one shape, each with numbers of its own.  x: count, batch, INPUTS."""

    def __init__(self, count, outputs=ACTION, hidden=HIDDEN, last=0.01):
        super().__init__()
        sizes = [INPUTS, *hidden, outputs]
        self.w = torch.nn.ParameterList()
        self.b = torch.nn.ParameterList()
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            w = torch.empty(count, a, b)
            for k in range(count):
                torch.nn.init.orthogonal_(w[k], last if i == len(sizes) - 2 else math.sqrt(2))
            self.w.append(torch.nn.Parameter(w))
            self.b.append(torch.nn.Parameter(torch.zeros(count, 1, b)))

    def forward(self, x):
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = torch.baddbmm(b, x, w)
            if i + 1 < len(self.w):
                x = torch.tanh(x)
        return x


def write_minds(minds, spread, path):
    """What the game reads: 'GOLN', kinds, golems and workers of each, the sizes of the layers, then every network's numbers and how much it wavers."""
    import numpy as np
    sizes = [INPUTS, *HIDDEN, ACTION]
    with open(path, "wb") as f:
        f.write(np.array([0x4E4C4F47, len(KINDS), EACH, EACH_WORKER, len(sizes), *sizes], dtype="<u4").tobytes())
        for k in range(COUNT):
            for w, b in zip(minds.w, minds.b):
                f.write(w[k].detach().cpu().numpy().astype("<f2").tobytes())
                f.write(b[k, 0].detach().cpu().numpy().astype("<f2").tobytes())
            f.write(spread[k].detach().cpu().numpy().astype("<f2").tobytes())
