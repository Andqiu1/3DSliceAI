"""Train the village's materials into one small generator (brick, stone, plaster, roof tiles, cobbles, wood, ground).

    python scripts/train_village.py --widths 144,72,36 --steps 40000 --out runs/village_s --device gpu
    python scripts/train_village.py --init-from models/universal_height/model.pt --steps 15000 --out runs/village_l

The network is the project's generator (src/texsynth/model.py) with the inputs the Unreal plugin supports, so
scripts/export_unreal_texture.py ships it unchanged.  It differs from scripts/train_universal.py in three ways:

  * a fixed set of materials with a learned code each and no encoder, so the whole network serves these materials;
  * the width is free: a laptop's processor makes a village's materials with it, so it should be small;
  * the hashed noise is made on the GPU (the same integers as texsynth.noise, checked at the start of every run).

Materials with a photo in assets/ are learned from the photo.  The others are learned from what the shared model
(models/universal_height) makes of them, since their photos are not in the repository.
"""
import argparse, json, math, os, random, sys, time
import numpy as np
import torch
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from texsynth import checkpoint
from texsynth.data import stretch_to_unit
from texsynth.device import pick_device
from texsynth.loss import (VGGSlicedLoss, spectrum_loss, patchiness_loss, color_stats_loss, autocorr_loss,
                           color_height_loss, slope_loss)
from texsynth.maps import generate_maps, load_height
from texsynth.model import Generator, GenConfig
from texsynth.noise import (N_PL, PL_UNIT, _SQRT3, build_input, canon_params, noise_field, param_lattice_field)
from texsynth.region import STAGE_NOISE_LEVEL, generate_region

ALIGN = 8                                   # as scripts/train.py: a random shift against VGG's pooling grid

# name -> (where the example comes from, lattice of its joints or None to take the shared model's, turns allowed).
# A lattice is (pitch across, pitch down, bond, rows run down, strength across, strength down), in pixels of the
# 1024 px photo.  The old bricks, the cobbles and the clay tiles have uneven courses, which the automatic estimate
# leaves out; the pitches here are counted off the photos (14 courses, 10 rows, 23 columns).
MATERIALS = {
    "random_bricks_thick": ("photo", (146.3, 73.14, 0.5, 0, 0.5, 1.0), False),
    "castle_brick_broken_06": ("shared", None, False),
    "seaworn_sandstone_brick": ("shared", None, False),
    "patterned_clay_plaster": ("shared", None, True),
    "plaster_grey_04": ("shared", None, True),
    "clay_roof_tiles_02": ("photo", (44.5, 78.0, 0.5, 1, 1.0, 1.0), False),
    "red_slate_roof_tiles_01": ("shared", None, False),
    "cobblestone_floor_08": ("photo", (113.8, 102.4, 0.5, 0, 1.0, 1.0), False),
    "wooden_floor_01": ("shared", None, False),
    "distressed_painted_planks": ("shared", None, False),
    "pine": ("photo", None, False),
    "rough_pine_door": ("shared", None, False),          # dark, stained wood: the village's rotting timber
    "trail": ("photo", (0, 0, 0, 0, 0, 0), True),
    "soil": ("photo", (0, 0, 0, 0, 0, 0), True),
    "withered_grass": ("shared", None, True),
    "dark_rock": ("photo", (0, 0, 0, 0, 0, 0), True),
}

M64 = (1 << 64) - 1


def _s(v):
    """A 64-bit pattern as the signed integer torch stores."""
    v &= M64
    return v - (1 << 64) if v >> 63 else v


GOLDEN, CX, CY = _s(0x9E3779B97F4A7C15), _s(0xD6E8FEB86659FD93), _s(0xA0761D6478BD642F)
MIX1, MIX2 = _s(0xBF58476D1CE4E5B9), _s(0x94D049BB133111EB)


def _shr(z, n):
    return (z >> n) & ((1 << (64 - n)) - 1)


def _mix(z):
    z = (z ^ _shr(z, 30)) * MIX1
    z = (z ^ _shr(z, 27)) * MIX2
    return z ^ _shr(z, 31)


def _mix_int(z):
    z &= M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def _base(seed, level):
    return _s(_mix_int(((seed & M64) + 0x9E3779B97F4A7C15 * (level + 1)) & M64))


def _unit(h):
    return (_shr(h, 40).float() / float(1 << 24) * 2.0 - 1.0) * float(_SQRT3)


def _hash(base, *keys):
    h = base
    for k in keys:
        h = _mix(h ^ _mix(k * GOLDEN + CX))
    return h


def noise(seed, x0, y0, w, h, channels, level):
    """texsynth.noise.noise_field for a batch of windows (x0, y0: int64 tensors): (N, channels, h, w)."""
    base, dev = _base(seed, level), x0.device
    hx = _mix(base ^ _mix((x0[:, None] + torch.arange(w, device=dev)) * GOLDEN + CX))
    hy = _mix(base + _mix((y0[:, None] + torch.arange(h, device=dev)) * GOLDEN + CY))
    cell = _mix(hy[:, :, None] ^ (hx[:, None, :] * CX))
    ch = (torch.arange(channels, device=dev) + 1) * GOLDEN
    return _unit(_mix(cell[:, None] + ch[None, :, None, None]))


def coarse_noise(seed, x0, y0, w, h, f, ch, level):
    """One interpolated coarse level of texsynth.noise.build_input for a batch of windows."""
    dev = x0.device
    ix, iy = x0[:, None] + torch.arange(w, device=dev), y0[:, None] + torch.arange(h, device=dev)
    cx, cy = torch.div(ix, f, rounding_mode="floor"), torch.div(iy, f, rounding_mode="floor")
    smooth = lambda i, c: (lambda t: (t * t * (3.0 - 2.0 * t)).float())((i - c * f).double() / f)
    sx, sy = smooth(ix, cx)[:, None, None, :], smooth(iy, cy)[:, None, :, None]
    cx0, cy0 = cx[:, 0], cy[:, 0]
    nw, nh = w // f + 3, h // f + 3
    c = noise(seed, cx0, cy0, nw, nh, ch, level)
    jx, jy = cx - cx0[:, None], cy - cy0[:, None]
    n = len(x0)
    take = lambda ay, ax: c[torch.arange(n, device=dev)[:, None, None], :, (jy + ay)[:, :, None], (jx + ax)[:, None, :]].permute(0, 3, 1, 2)
    top = (1 - sx) * take(0, 0) + sx * take(0, 1)
    bot = (1 - sx) * take(1, 0) + sx * take(1, 1)
    return ((1 - sy) * top + sy * bot) / torch.sqrt(((1 - sx) ** 2 + sx ** 2) * ((1 - sy) ** 2 + sy ** 2))


def lattice(seed, x0, y0, w, h, params, stride):
    """texsynth.noise.param_lattice_field for one window, on the GPU: (N_PL, h, w)."""
    dev = x0.device
    Px, Py, num, den, vert, sx, sy = canon_params(params)
    if not (Px or Py):
        return torch.zeros(N_PL, h, w, device=dev)
    X = int(x0) * stride + torch.arange(w * stride, device=dev)
    Y = int(y0) * stride + torch.arange(h * stride, device=dev)
    Pu, Pv, U, V = (Px, Py, X[None, :], Y[:, None]) if vert == 0 else (Py, Px, Y[:, None], X[None, :])
    base = _base(seed, 900)
    ub = base & M64

    def h1(k):                                  # _hash_vals for one plain integer key
        return _mix_int(ub ^ _mix_int((k * 0x9E3779B97F4A7C15 + 0xD6E8FEB86659FD93) & M64))
    off_u, off_v = (h1(1) % Pu if Pu else 0), (h1(2) % Pv if Pv else 0)
    fl = lambda a, p: torch.div(a, p, rounding_mode="floor")
    if Pv:
        vq = PL_UNIT * V + off_v; r = fl(vq, Pv); remv = vq - r * Pv
    else:
        r, remv = torch.zeros_like(V), None
    shift = ((r % Pu) * (Pu * num // den)) % Pu if (Pu and Pv and num) else 0
    if Pu:
        uq = PL_UNIT * U + off_u + shift; c = fl(uq, Pu); remu = uq - c * Pu
    else:
        c, remu = torch.zeros_like(U), None
    shape = (h * stride, w * stride)
    out = torch.zeros((N_PL,) + shape, device=dev)
    sa = max(sx, sy)
    k3 = _mix(base ^ _mix(torch.tensor(3, device=dev) * GOLDEN + CX))
    out[0] = _unit(_mix(_mix(k3 ^ _mix(r * GOLDEN + CX)) ^ _mix(c * GOLDEN + CX))).expand(shape) * sa
    if Pv:
        k4 = _mix(base ^ _mix(torch.tensor(4, device=dev) * GOLDEN + CX))
        out[1] = _unit(_mix(k4 ^ _mix(r * GOLDEN + CX))).expand(shape) * sa

    def feats(rem, P):
        if rem is None:
            return None
        frac = rem.double() / P
        d = torch.minimum(rem, P - rem).double() / PL_UNIT
        a = frac * 2 * math.pi
        return [2 * torch.minimum(frac, 1 - frac), d.clamp(max=12.0) / 12.0, torch.sin(a), torch.cos(a)]
    fu, fv = feats(remu, Pu), feats(remv, Pv)
    fx, fy = (fu, fv) if vert == 0 else (fv, fu)
    for fs, s_, idx in ((fx, sx, (2, 4, 6, 7)), (fy, sy, (3, 5, 8, 9))):
        if fs is not None:
            for ch, f in zip(idx, fs):
                out[ch] = f.float().expand(shape) * s_
    return out if stride == 1 else torch.nn.functional.avg_pool2d(out[None], stride)[0]


def batch_inputs(model, seed, bs, patch, params, rng, device):
    """Inputs of `bs` patches at random places far apart: (z, crop, stages), as scripts/train.py noise_batch."""
    cfg, S = model.cfg, model.stride
    a0, a1 = model.in_range(0, patch)
    crop, n = -model.out_range(a0, a1)[0], a1 - a0
    x = torch.tensor([rng.randint(-2**38, 2**38) + a0 for _ in range(bs)], device=device)
    y = torch.tensor([rng.randint(-2**38, 2**38) + a0 for _ in range(bs)], device=device)
    parts = [noise(seed, x, y, n, n, cfg.noise_ch, 0)]
    for lv, (f, ch) in enumerate(cfg.coarse, start=1):
        parts.append(coarse_noise(seed, x, y, n, n, f, ch, lv))
    parts.append(torch.stack([lattice(seed, x[i], y[i], n, n, params[i], S) for i in range(bs)]))
    z = torch.cat(parts, 1)
    stages = []
    for s, (lo, hi) in enumerate(model.stage_windows(0, n), start=1):     # the same offsets for every sample
        k = 2 ** s
        xs, ys, m = x * k + lo, y * k + lo, hi - lo
        stages.append(torch.cat([torch.stack([lattice(seed, xs[i], ys[i], m, m, params[i], S >> s) for i in range(bs)]),
                                 noise(seed, xs, ys, m, m, cfg.noise_stages, STAGE_NOISE_LEVEL + s)], 1))
    return z, crop, stages


def check_inputs(model, seed, device):
    """The inputs made here against texsynth's own, for one window with a lattice."""
    from texsynth.region import stage_inputs
    cfg, p = model.cfg, (146.3, 73.14, 0.5, 0, 0.5, 1.0)

    class Fixed:
        def __init__(self, v): self.v = list(v)
        def randint(self, a, b): return self.v.pop(0)
    X, Y = -987654321, 123456789
    z, _, st = batch_inputs(model, seed, 1, 64, [p], Fixed((X, Y)), device)
    a0, a1 = model.in_range(0, 64)
    z0 = build_input(cfg.noise_ch, cfg.coarse, seed, X + a0, Y + a0, a1 - a0, a1 - a0, plattice=p, stride=model.stride)
    s0 = stage_inputs(model, seed, X + a0, Y + a0, X + a1, Y + a1, p)
    worst = max([(z[0].cpu() - z0).abs().max().item()] + [(a[0].cpu() - b).abs().max().item() for a, b in zip(st, s0)])
    print(f"inputs made on {device} against texsynth.noise: largest difference {worst:.2e}", flush=True)
    assert worst < 2e-3, "the GPU noise differs from texsynth.noise"


def load_examples(names, shared, device):
    """{name: (4, H, W) float16 colour and height} and {name: lattice}."""
    model, codes, seed = checkpoint.load(shared, device)
    lat = checkpoint.load_lattice_params(shared)
    ex, params = {}, {}
    for n in names:
        kind, lattice_, _ = MATERIALS[n]
        params[n] = tuple(lattice_ if lattice_ is not None else lat.get(n, (0,) * 6))
        if kind == "photo":
            d = os.path.join(ROOT, "assets", "polyhaven", n)
            d = d if os.path.exists(d + "_diff.png") else os.path.join(ROOT, "assets", n)
            rgb = torch.from_numpy(np.asarray(Image.open(d + "_diff.png").convert("RGB")).copy()).permute(2, 0, 1).float() / 255
            h = torch.from_numpy(load_height(d + "_disp.png"))
        else:
            m = generate_maps(model, seed, 0, 0, 1024, 1024, device=device, code=codes[n], lattice_params=lat.get(n, (0,) * 6))
            rgb = torch.from_numpy(m["diffuse"]).permute(2, 0, 1).float() / 255
            h = torch.from_numpy(m["height"].astype(np.float32) / 65535)
        ex[n] = torch.cat([rgb, stretch_to_unit(h)[0][None]]).to(device).half()
    return ex, params


def example_crop(x, size, rng, wrap, turn):
    _, H, W = x.shape
    if wrap:                                   # Poly Haven's photos tile
        x = torch.roll(x, (-rng.randrange(H), -rng.randrange(W)), (1, 2))[:, :size, :size]
    else:
        a, b = rng.randrange(H - size + 1), rng.randrange(W - size + 1)
        x = x[:, a:a + size, b:b + size]
    if turn:
        x = torch.rot90(x, rng.randrange(4), (1, 2))
        if rng.random() < 0.5:
            x = x.flip(2)
    return x.float()


def sheet(model, ex, params, names, seed, device, size=320):
    """Per material: generated colour, the example's colour, generated height, the example's height."""
    im = Image.new("RGB", (size * len(names), 4 * size))
    grey = lambda a: Image.fromarray(a).convert("RGB")
    for i, n in enumerate(names):
        g = generate_region(model, seed, 700001, -3, size, size, device=device, code=model.texture_code(i).detach(), lattice_params=params[n])
        e = (ex[n][:, :size, :size].float().clamp(0, 1) * 255).byte().cpu().numpy()
        im.paste(Image.fromarray(g[..., :3]), (i * size, 0)); im.paste(Image.fromarray(np.ascontiguousarray(e[:3].transpose(1, 2, 0))), (i * size, size))
        im.paste(grey(g[..., 3]), (i * size, 2 * size)); im.paste(grey(e[3]), (i * size, 3 * size))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default=",".join(MATERIALS))
    ap.add_argument("--shared", default=os.path.join(ROOT, "models", "universal_height", "model.pt"))
    ap.add_argument("--init-from", default="", help="start from this shared model (its widths and codes are taken)")
    ap.add_argument("--widths", default="144,72,36")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, default=384)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--w-ac", type=float, default=1.0)
    ap.add_argument("--ac-lag", type=int, default=120)
    ap.add_argument("--w-patchy", type=float, default=0.3)
    ap.add_argument("--hours", type=float, default=0.0, help="stop after this long (the learning rate follows the clock)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = pick_device(a.device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    os.makedirs(a.out, exist_ok=True)
    names = a.names.split(",")
    ex, params = load_examples(names, a.shared, dev)
    print(f"{len(names)} materials: " + ", ".join(f"{n} ({MATERIALS[n][0]})" for n in names), flush=True)

    torch.manual_seed(0)
    if a.init_from:
        ck = torch.load(a.init_from, map_location="cpu")
        cfg = GenConfig.from_dict({**ck["cfg"], "n_textures": len(names)})
        model = Generator(cfg)
        state = {k: v for k, v in ck["state"].items() if k != "embed.weight"}
        model.load_state_dict(state, strict=False)
        with torch.no_grad():
            for i, n in enumerate(names):
                if n in ck["extra_codes"]:
                    model.embed.weight[i] = ck["extra_codes"][n].reshape(-1).float()
                elif n in ck["names"]:                 # one of this script's own models: train it further
                    model.embed.weight[i] = ck["state"]["embed.weight"][ck["names"].index(n)]
    else:
        cfg = GenConfig(noise_ch=16, coarse=((2, 6), (4, 6), (8, 6), (16, 6), (32, 6), (64, 6)), out_ch=4, n_textures=len(names),
                        widths=tuple(int(w) for w in a.widths.split(",")), plattice=True, plattice_stages=True, noise_stages=8)
        model = Generator(cfg)
    model.to(dev)
    print(f"widths {cfg.widths}: {model.n_params():,} parameters, receptive field {model.receptive_field()} px", flush=True)
    check_inputs(model, a.seed, dev)
    vgg = VGGSlicedLoss().to(dev)
    codes = [p for n, p in model.named_parameters() if n.startswith("embed")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("embed")]
    opt = torch.optim.Adam([{"params": rest, "lr": a.lr}, {"params": codes, "lr": a.lr * 3}])
    base_lr = [g["lr"] for g in opt.param_groups]
    rng, t0, seen = random.Random(a.seed), time.time(), {n: [] for n in names}

    def save(step):
        model.eval()
        checkpoint.save(os.path.join(a.out, "model.pt"), model.cpu(), names, a.seed, lattice_params=params)
        model.to(dev)
        sheet(model, ex, params, names, a.seed, dev).save(os.path.join(a.out, "samples.png"))
        json.dump({"step": step, "seconds": time.time() - t0, "loss": {n: float(np.mean(v[-50:])) if v else None for n, v in seen.items()}},
                  open(os.path.join(a.out, "log.json"), "w"), indent=1)
        model.train()

    model.train(); step = 0
    while True:
        done = step / a.steps if not a.hours else (time.time() - t0) / (a.hours * 3600)
        if done >= 1.0:
            break
        step += 1
        warm = min(1.0, step / 500)
        for g, b in zip(opt.param_groups, base_lr):
            g["lr"] = b * warm * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * done)))
        # every material equally often, in a new order each round
        idx = [(k % len(names)) for k in range((step - 1) * a.batch, step * a.batch)]
        pick = [names[i] for i in idx]
        with torch.no_grad():
            z, c, stages = batch_inputs(model, a.seed, a.batch, a.patch, [params[n] for n in pick], rng, dev)
            n_out = a.patch - ALIGN
            ref = torch.stack([example_crop(ex[n], n_out, rng, MATERIALS[n][0] == "photo", MATERIALS[n][2]) for n in pick])
        gen = model(z, model.embed(torch.tensor(idx, device=dev)), stages=stages)[..., c:c + a.patch, c:c + a.patch]
        oy, ox = rng.randrange(ALIGN), rng.randrange(ALIGN)
        gen = gen[..., oy:oy + n_out, ox:ox + n_out]
        gh, rh = gen[:, 3:4].expand(-1, 3, -1, -1), ref[:, 3:4].expand(-1, 3, -1, -1)
        gc, rc = gen[:, :3], ref[:, :3]
        fg, fgh = vgg.feats(gc), vgg.feats(gh)
        with torch.no_grad():
            fr, frh = vgg.feats(rc), vgg.feats(rh)
        l_c = vgg.sw(fg, fr)
        l_h = vgg.sw(fgh, frh) + vgg.sw(vgg.joint(fg, fgh), vgg.joint(fr, frh))
        l_hs = (gh.mean((2, 3)) - rh.mean((2, 3))).abs().mean() + (gh.std((2, 3)) - rh.std((2, 3))).abs().mean()
        l_ac = autocorr_loss(gc, rc, a.ac_lag) + autocorr_loss(gh, rh, a.ac_lag)
        l_o = (color_stats_loss(gc, rc) + 0.02 * (spectrum_loss(gc, rc) + spectrum_loss(gh, rh))
               + a.w_patchy * patchiness_loss(gc, rc) + color_height_loss(gen, ref) + 0.5 * slope_loss(gh[:, :1], rh[:, :1]))
        loss = l_c + l_h + l_hs + a.w_ac * l_ac + l_o
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(rest + codes, 1.0); opt.step()
        if step % 100 == 0 or step == 1:
            print(f"step {step:6d} {100 * done:5.1f}%  loss {loss.item():.4f} (colour {l_c.item():.4f} height {l_h.item():.4f} ac {l_ac.item():.3f}) "
                  f"{time.time() - t0:6.0f}s", flush=True)
        if step % a.save_every == 0:
            save(step)
    save(step)
    print(f"done after {step} steps, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
