"""Lessons for the golems' minds: what a sensible golem would do now, as an answer its network could give.

Left alone, the networks find out how to greet, dance and rest, but hardly ever that a talk needs a listener or that a stone is picked up by
stooping over it with both hands.  So they first copy this guide (scripts/train/train_golems.py), each in its own temperament, and then go on by themselves
and are paid for what they enjoy.  The game does not have the guide, only the networks.
"""
import math

import torch

from . import golem_body as M
from .golems import FEELERS, HEARS, NEAR, TRAIT_NAMES, rel


def inverse(x, top=0.985):
    return torch.atanh(x.clamp(-top, top))


def lesson(y, traits):
    """For every golem of the yard an answer (W N ACTION), split as the network's: turn, walk, how much of each movement, tones, tempo, hands, eye, loud, fact."""
    W, N, dev = y.W, y.N, y.device
    T = dict(zip(TRAIT_NAMES, traits.unbind(-1)))
    e, soc, play, wander, fear = y.need.unbind(-1)
    w = y.words
    O, I = torch.zeros(W, N, device=dev), torch.ones(W, N, device=dev)
    j = y.others                                                                                       # W N NEAR
    pick = lambda t: t[:, None].expand(W, N, N, *t.shape[2:]).gather(2, j.view(W, N, NEAR, *[1] * (t.dim() - 2)).expand(W, N, NEAR, *t.shape[2:]))
    ij = lambda t: t.gather(2, j)
    ji = lambda t: t.transpose(1, 2).gather(2, j)
    far, c, _ = rel(y.p[:, :, None], y.h[:, :, None], y.p[:, None])
    d, facing, faced = ij(far), ij(c), ji(c)
    there = d < 8
    ow = pick(w)                                                                                       # what the others do
    oready = (ow[..., M.GUARD] + ow[..., M.STRIKE] + ow[..., M.DUCK]) > 0.4
    ready = w[..., M.GUARD] + w[..., M.STRIKE] + w[..., M.DUCK]
    oloud, ofear, ohold, owork = pick(y.loud), pick(fear), pick((y.hold >= 0).float()) > 0, pick(y.worker.float()) > 0
    fond, met, asked, fived, bout = ij(y.fond), ij(y.met) <= 0, ji(y.asked) > 0, ij(y.fived) <= 0, ij(y.bout)
    lacks = y.lacks()
    news = lacks.any(-1).float().gather(2, j) > 0                                                      # it could tell them something
    listens = lacks.any(-1).float().transpose(1, 2).gather(2, j) > 0                                   # they could tell it
    holding = y.hold >= 0
    yd, yc, _ = rel(y.p, y.h, y.you[:, None])
    swinging = (y.swing > 0)[:, None]

    U, G, D, V = [], [], [], []                                                                        # how good, where to, how near, how fast
    words, eye, loud, tones, tempo = [], [], [], [], []

    def option(good, to, near, speed, word, look=None, says=None, tone=None, rate=None):
        """word: W N NW, or one movement; tone: large, side, high, open."""
        U.append(good); G.append(to); D.append(near if torch.is_tensor(near) else near * I); V.append(speed if torch.is_tensor(speed) else speed * I)
        words.append(word if torch.is_tensor(word) else of(word))
        eye.append(look if torch.is_tensor(look) else torch.full((W, N), 0 if look is None else look, device=dev))
        loud.append(O if says is None else says)
        tones.append(torch.stack([x if torch.is_tensor(x) else x * I for x in (tone or (0, 0, 0, 0))], -1))
        tempo.append(rate if torch.is_tensor(rate) else (1.0 if rate is None else rate) * I)

    def of(word):
        """One movement and nothing else."""
        return torch.nn.functional.one_hot(torch.full((W, N), word, device=dev), M.NW).float()

    def best(score, ok):
        s, k = score.masked_fill(~ok, -9.0).max(-1)
        g = lambda t: t.gather(2, k[..., None])[..., 0]
        q = j.gather(2, k[..., None])
        return s, k, g, y.p.gather(1, q[..., 0][..., None].expand(W, N, 2))

    side = torch.sign(torch.sin(3 * y.mean[..., 0] + 2 * y.mean[..., 1]))
    # Somewhere new; its hands take part in what it thinks.
    away = y.p - y.mean
    out = y.p + 2.0 * away / away.norm(dim=-1, keepdim=True).clamp(min=0.05) + 0.35 * torch.stack([y.h.cos(), y.h.sin()], -1)
    option(0.25 + 0.9 * T["wander"] * wander, out, 0.0, 0.55 + 0.7 * T["wander"].clamp(max=1.2) * (e > 0.3), M.EASE, tone=(0, side, 0, 0.2))
    option(0.30 * I + 0.1 * w[..., M.EASE], y.p, 0.0, 0.0, M.EASE, tone=(0, side, 0, torch.where(y.bored > 0.5, 0.8 * I, -0.8 * I)))
    # Bored: it ponders.
    option(0.05 + 0.75 * y.bored + 0.45 * (w[..., M.PONDER] > 0.4) * (y.bored > 0.08), y.p, 0.0, 0.0, M.PONDER, tone=(0, side, torch.where(y.bored > 0.45, 0.7 * I, -0.8 * I), 0), rate=1.1)
    # Tired: it sits, best beside another.
    option(T["rest"] * (1 - e) * 1.25 + 1.2 * (e < 0.12) + (w[..., M.SIT] > 0.4) * (e < 0.93) * 0.7, y.p, 0.0, 0.0, M.SIT, tone=(torch.where(e > 0.6, 0.7 * I, -0.5 * I), side, 0, torch.where(soc > 0.5, -0.6 * I, 0.7 * I)))
    # Dancing, sooner where others dance.
    dances = ((ow[..., M.STEP_] + ow[..., M.WHIRL] > 0.45) & (d < 3.2)).any(-1)
    mine = (w[..., M.STEP_] + w[..., M.WHIRL]) > 0.4
    option((T["play"] * (0.75 * play + 0.45 * dances * (play > 0.2)) + 0.35 * mine * (play > 0.12)) * (e > 0.15), y.p, 0.0, 0.0, torch.where((play > 0.55)[..., None], of(M.WHIRL), of(M.STEP_)), tone=(0.4, 0, 0, 0))
    # Greeting whom it has not met.
    s, k, g, q = best(0.55 + 0.5 * soc[..., None] + 0.9 * asked - 0.08 * d, there & met & (d < 4.4) & (faced > -0.2))
    now = g(facing) > 0.65
    option(s * (0.35 + 0.65 * T["company"]) + 0.4 * (w[..., M.HAIL] > 0.4), q, 1.1, 0.5, torch.where(now[..., None], of(M.HAIL), of(M.EASE)), look=k, tone=(0.3, side, 0, 0), rate=1.7)
    option(torch.where((yd < 4.8) & (y.met_you <= 0) & ~swinging, T["people"] * 0.95, -9 * I), y.you[:, None].expand(W, N, 2), 1.4, 0.7, torch.where((yc > 0.65)[..., None], of(M.HAIL), of(M.EASE)), look=3, tone=(0.6, side, 0.4, 0), rate=1.7)
    # Staying with the person.
    option(torch.where((yd > 2.6) & (yd < 8) & ~swinging, 0.75 * T["people"] * (0.3 + y.fond_you) * (0.3 + 0.7 * soc), -9 * I), y.you[:, None].expand(W, N, 2), 1.7, 1.0, M.EASE, look=3)
    # A talk.  Whoever has begun goes on; the other turns to it and listens, and answers when it has done.
    omine = ow[..., M.TALK] + ow[..., M.POINT]
    mytalk = (w[..., M.TALK] + w[..., M.POINT])[..., None]
    first = (oloud < 0.2) | (mytalk > omine + 0.02)
    s, k, g, q = best(0.55 + 0.7 * soc[..., None] + 0.2 * fond - 0.12 * d + 0.5 * (mytalk > 0.3), there & news & first & (d < 4) & ~oready)
    near = (g(d) < 1.7) & (g(facing) > 0.55)
    shows = (y.beat.cos() > 0.2) & (g(d) < 1.5)
    talk = torch.where(near[..., None], torch.where(shows[..., None], 0.75 * of(M.TALK) + 0.25 * of(M.POINT), of(M.TALK)), of(M.EASE))
    option(s * (0.25 + 0.75 * T["company"]), q, 0.85, 0.9, talk, look=k, says=0.95 * near, tone=(0.5 * (soc - 0.5), side, 0.5 * y.beat.sin(), 0.4), rate=1.15)
    s, k, g, q = best(0.95 + 0.6 * soc[..., None] + 0.2 * fond - 0.15 * d + 0.3 * (omine > mytalk), there & (oloud > 0.15) & (faced > 0.4) & (d < HEARS) & ~first)
    option(s * (0.3 + 0.7 * T["company"].clamp(max=1.3)), q, 0.85, 0.6, torch.where((g(facing) > 0.5)[..., None], of(M.HEED), of(M.EASE)), look=k, tone=(0.2, side, 0, torch.where(soc > 0.5, 0.7 * I, -0.5 * I)), rate=0.9)
    # Sparring.  It puts its fists up before one that might like that; it strikes only at one that is ready.
    s, k, g, q = best(0.75 * play[..., None] + 0.75 * oready - 0.10 * d + 0.1 * fond, there & (d < 3.0) & ~ohold & (ofear < 0.4) & (oready | (~owork & (omine < 0.4) & (ow[..., M.SIT] < 0.4))))
    close = (g(d) < 0.95) & (g(facing) > 0.6)
    comes = g(ow[..., M.STRIKE]) > 0.45
    hits = g(oready.float()) > 0
    hand = (y.hand[:, None] - torch.cat([100 * y.p, 45 * I[..., None]], -1)[:, :, None, None]).norm(dim=-1).amin(-1).gather(2, j).gather(2, k[..., None])[..., 0]
    ducks = comes & ((hand < 34) | ((w[..., M.DUCK] > 0.2) & (w[..., M.DUCK] < 0.9))) & (w[..., M.DUCK] < 0.9) & (torch.sin(1.7 * y.beat + 5 * y.mean[..., 0]) + T["play"] > 0.9)
    guards = ~ducks & ((w[..., M.STRIKE] > 0.9) | (~hits) | ((w[..., M.GUARD] > 0.35) & (w[..., M.GUARD] < 0.85) & comes) | (y.stun > 0))
    fight = torch.where(ducks[..., None], of(M.DUCK), torch.where(guards[..., None], of(M.GUARD), of(M.STRIKE)))
    fight = torch.where(close[..., None], fight, of(M.EASE))
    option((s * T["play"] + 0.45 * (ready > 0.4) * hits * (play > 0.12)) * (e > 0.2) * (~y.worker | hits) - 9.0 * (play < 0.12), q, 0.49, 0.9, fight, look=k, tone=(0.4, side, torch.where(comes, 0.6 * I, -0.1 * I), side * 0.8), rate=1.5)
    # Palms: to end a fight with, or just so with a friend.
    offered = ow[..., M.PALMS] > 0.4
    s, k, g, q = best(1.0 * offered + 0.9 * bout + 0.4 * fond * play[..., None] + 0.4 * y.joy[..., None] + 0.25 - 0.12 * d, there & fived & (d < 2.2) & (fond > 0.35) & ~ohold & ((bout > 0.25) | offered | (fond > 0.55)))
    option((s * (0.35 + 0.35 * T["play"] + 0.35 * T["company"]) + 0.4 * (w[..., M.PALMS] > 0.4)) * (1 - 0.8 * (ready > 0.4) * (play > 0.25)), q, 0.55, 0.7, torch.where(((g(d) < 0.75) & (g(facing) > 0.6))[..., None], of(M.PALMS), of(M.EASE)), look=k, tone=(0.5, 0, 0, 0), rate=1.35)
    # An embrace for one that is afraid, or for a dear friend.
    s, k, g, q = best(1.2 * (ofear > 0.45) + 0.85 * (fond > 0.65) * soc[..., None] + 0.6 * bout * fond - 0.1 * d, there & (d < 2.8) & (fond > 0.4) & ~oready & ~ohold & (ow[..., M.SWING] < 0.3) & ((ofear > 0.45) | (soc[..., None] > 0.45)))
    option(s * T["company"] * (fear < 0.5) + 0.5 * (w[..., M.HUG] > 0.4), q, 0.44, 0.6, torch.where(((g(d) < 0.62) & (g(facing) > 0.6))[..., None], of(M.HUG), of(M.EASE)), look=k, tone=(0, side, 0, -0.3), rate=0.8)
    # Work: a stone, and on to the heap, or into the hands of one that holds them out.
    sd, sk = y.lies()
    stone = y.stone.gather(1, sk[..., None].expand(W, N, 2))
    _, sc, _ = rel(y.p, y.h, stone)
    at = (sd < 0.40) & (sc > 0.8)
    lifts = torch.where(at[..., None], of(M.STOOP), of(M.EASE))
    option(torch.where((sd < 7) & ~holding & ~y.worker, T["work"] * 0.62 * (0.4 + 0.6 * e) + 0.6 * (at & (w[..., M.STOOP] > 0.3)) + 0.25 * (sd < 1.2), -9 * I), stone, 0.23, torch.where(sd < 0.9, 0.45 * I, 0.95 * I), lifts, look=4)
    heap = y.heap[:, None].expand(W, N, 2)
    hd, hc, _ = rel(y.p, y.h, heap)
    over = (hd < 0.62) & (hc > 0.5)
    option(torch.where(holding, 2.0 * I, -9 * I), heap, 0.42, 0.95, torch.where(over[..., None], of(M.EASE), of(M.BEAR)), look=5, tone=(torch.where(hd < 1.0, 0.8 * I, -0.5 * I), 0, 0, 0))
    asks = (ow[..., M.BEAR] > 0.35) & ~ohold & ~owork
    s, k, g, q = best(2.3 + 1.5 * asks - 0.3 * d, there & ~ohold & ~owork & (d < 1.6) & (fived | asks) & ~oready & (faced > 0.3))
    hands = (g(d) < 0.60) & (g(facing) > 0.75) & (g(asks.float()) > 0) & (w[..., M.BEAR] > 0.6)
    option(torch.where(holding & (T["company"] > 0.75), s, -9 * I), q, 0.54, 0.6, torch.where(hands[..., None], of(M.EASE), of(M.BEAR)), look=k, tone=(0.9, 0, 0, 0))
    s, k, g, q = best(1.5 - 0.5 * d, there & ohold & (d < 1.1) & (faced > 0.6) & fived)
    option(torch.where(~holding & ~y.worker, s, -9 * I), q, 0.54, 0.4, M.BEAR, look=k, tone=(0.8, 0, 0, 0))
    # A worker: its pieces first, then its rock.
    option(torch.where(y.worker & (sd < 5), 0.55 * T["work"] + 0.4 * at, -9 * I), stone, 0.23, torch.where(sd < 0.9, 0.45 * I, 1.1 * I), lifts, look=4)
    rd, rc, _ = rel(y.p, y.h, y.rock)
    hews = (rd < 0.72) & (rd > 0.22) & (rc > 0.88)
    clear = ~((d < 0.8) & (facing > 0.75)).any(-1)
    option(torch.where(y.worker, (0.30 + 0.25 * (w[..., M.SWING] > 0.3)) * T["work"] * (0.35 + 0.65 * (e > 0.2)), -9 * I), y.rock, 0.5, 1.15, torch.where((hews & clear)[..., None], of(M.SWING), of(M.EASE)), look=6, rate=1.2, tone=(0.3, 0, 0, 0))
    # What it feels shows.
    option(torch.where(y.joy > 0.3, 0.35 + 1.0 * y.joy, -9 * I) * (1 - 0.7 * (ready > 0.4)), y.p, 0.0, 0.0, torch.where((y.joy > 0.72)[..., None], of(M.CHEER), of(M.LAUGH)), tone=(0.4, 0, 0, 0), rate=1.4)
    # Danger: off, and then small.
    bd, _, _ = rel(y.p, y.h, y.bad[:, None].expand(W, N, 2))
    falls = (y.bad_left[:, None] > 0) & (bd < 2.0)
    risk = falls | (swinging & (yd < 2.9))
    off = torch.where(falls[..., None], y.bad[:, None], y.you[:, None].expand(W, N, 2))
    flee = y.p + (y.p - off) / (y.p - off).norm(dim=-1, keepdim=True).clamp(min=0.05) * 3
    option(torch.where(risk, 4 * I, -9 * I), flee, 0.0, 1.45, M.EASE)
    option(torch.where((fear > 0.45) & ~risk, 0.4 + 1.5 * fear * T["fear"], -9 * I), y.p, 0.0, 0.0, M.COWER, tone=(0, side, 0, 0))

    k = torch.stack(U, -1).argmax(-1)
    take = lambda l: torch.stack(l, 2).gather(2, k.view(W, N, 1, *[1] * (l[0].dim() - 2)).expand(W, N, 1, *l[0].shape[2:]))[:, :, 0]
    goal, near, fast, word, look, says, tone, rate = (take(x) for x in (G, D, V, words, eye, loud, tones, tempo))
    # The way there: along whichever feeler is free and points there best.
    gd = (goal - y.p).norm(dim=-1)
    bearing = torch.remainder(torch.atan2(*(goal - y.p).flip(-1).unbind(-1)) - y.h + math.pi, 2 * math.pi) - math.pi
    bearing = torch.where(gd < 0.03, O, bearing)
    walks = gd > near + 0.05
    f = torch.tensor(FEELERS, device=dev)
    reach = (gd / 2.0).clamp(max=1)[..., None]
    score = (bearing[..., None] - f).cos() - 1.3 * (y.feel() - (1 - reach)).clamp(min=0).pow(1.5)
    q = score.argmax(-1)
    lane = f[q]
    go = torch.where(walks & ((bearing - lane).abs() > 0.35), lane, bearing)
    stop = torch.where(go.abs() > 1.0, 0.25 * I, 1 - 0.5 * (go.abs() / 1.0))
    v = torch.where(walks, torch.minimum(fast, 0.10 + 2.2 * (gd - near)) * stop, O)
    turn = (4.0 * go).clamp(-3.1, 3.1) * torch.where((gd > 0.05), 1.0, 0.0)
    fact = lacks.gather(2, j.gather(2, look.clamp(max=NEAR - 1)[..., None])[..., None].expand(W, N, 1, lacks.shape[-1]))[:, :, 0]
    fact = torch.where(fact.any(-1), (fact.float() * (1 + y.known)).argmax(-1), y.known.argmax(-1))
    return dict(turn=inverse(turn / 3.2), walk=torch.where(v > 0.02, inverse(v / 1.5), -0.5 * I), words=word, tones=inverse(tone, 0.95), tempo=torch.logit(((rate - 0.35) / 1.75).clamp(0.02, 0.98)) / 1.5, eye=look, loud=torch.where(says > 0, 1.2 * I, -0.8 * I), fact=fact, option=k)


def answer(l):
    """The lesson as the numbers a network would give."""
    one = torch.nn.functional.one_hot
    logits = (l["words"].clamp(min=1e-3).log() / 4.0 + 1.45).clamp(-0.3, 1.45)
    z = torch.zeros_like(l["turn"])
    return torch.cat([l["turn"][..., None], l["walk"][..., None], logits, l["tones"], l["tempo"][..., None], z[..., None].expand(*z.shape, 6), 2.0 * one(l["eye"], 7), l["loud"][..., None], 2.0 * one(l["fact"], 3), z[..., None]], -1)


def loss(mean, l):
    """How far a network's answer is from the lesson: B ..., one number each."""
    ce = lambda logits, target: -(target * torch.log_softmax(logits, -1)).sum(-1)
    one = torch.nn.functional.one_hot
    words = ce(4.0 * mean[..., 2:2 + M.NW], l["words"]) + 0.02 * mean[..., 2:2 + M.NW].pow(2).sum(-1)
    q = 2 + M.NW
    rest = (mean[..., 0] - l["turn"]).pow(2) + 0.8 * (mean[..., 1] - l["walk"]).pow(2) + 0.15 * (mean[..., q:q + 4] - l["tones"]).pow(2).sum(-1) + 0.2 * (mean[..., q + 4] - l["tempo"]).pow(2)
    rest = rest + 0.02 * mean[..., q + 5:q + 11].pow(2).sum(-1) + 0.5 * ce(2.0 * mean[..., q + 11:q + 18], one(l["eye"], 7).float()) + 0.4 * (mean[..., q + 18] - l["loud"]).pow(2) + 0.15 * ce(2.0 * mean[..., q + 19:q + 22], one(l["fact"], 3).float())
    return words + rest
