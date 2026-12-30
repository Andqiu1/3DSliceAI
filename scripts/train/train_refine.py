"""Train the clean-up network on top of the exemplar patches (texsynth.refine) for regular and semi-regular
textures: the patch method's colour and height in, the same cleaned up out.

Each step takes random regions of the patch method far from the origin, runs the network and compares the result
with crops of the (flattened) photo: a patch discriminator at three scales that learns to tell them apart, the
sliced Wasserstein distance of VGG features (colour, and height on its own), and a hold on the layout (8 x 8 px
averages stay those of the patch method) so the network fixes seams instead of drawing a new texture.  The network
sees the patch method's seam map (where cells cross-fade); the discriminator judges the generated crops only there
(against whole photo crops), and the hold is released there, so all the pressure goes to the seams.

usage: python scripts/train/train_refine.py --out runs/refine_R1 --names a,b,c --eval x,y [--steps 3000]
"""
import argparse, json, os, pickle, random, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from texsynth.adversarial import MultiScaleDisc                          # noqa: E402
from texsynth.device import pick_device                                 # noqa: E402
from texsynth.loss import VGGSlicedLoss                                  # noqa: E402
from texsynth.maps import exemplar_height, load_height                   # noqa: E402
from texsynth.refine import DILATIONS, Refiner, Selector, patch_input, prepare   # noqa: E402

PREPS = {}


def load_prep(args):
    data, n = args
    rgb = np.asarray(Image.open(os.path.join(data, f"{n}_diff.png")).convert("RGB"), np.float32) / 255.0
    eh = exemplar_height(load_height(os.path.join(data, f"{n}_disp.png"))).numpy().astype(np.float32)
    if eh.shape != rgb.shape[:2]:
        eh = np.asarray(Image.fromarray(eh, mode="F").resize(rgb.shape[1::-1], Image.BILINEAR))
    return n, prepare(rgb, eh)


def _init(preps):
    PREPS.update(preps)


def sample(args):
    """One training pair: the patch method over a crop plus the halo at a random far position, a photo crop."""
    n, seed, halo, crop, r, parts = args
    rng = random.Random(r)
    p = PREPS[n]
    x0, y0 = rng.randrange(-10 ** 7, 10 ** 7), rng.randrange(-10 ** 7, 10 ** 7)
    inp = patch_input(p, seed, x0 - halo, y0 - halo, crop + 2 * halo, crop + 2 * halo, parts=parts).astype(np.float16)
    H, W = p["ex"].shape[:2]
    oy, ox = rng.randrange(H - crop + 1), rng.randrange(W - crop + 1)
    return inp.transpose(2, 0, 1).copy(), p["ex"][oy:oy + crop, ox:ox + crop].transpose(2, 0, 1).copy()


def seam_mask(seam, grow=4):
    """(N, 1, H, W) seam map -> 1 near a cross-fade (seam > 0.02, grown by `grow` px), else 0."""
    return F.max_pool2d((seam > 0.02).float(), 2 * grow + 1, stride=1, padding=grow)


def masked_mean(v, m):
    """Mean of score map v (N, 1, h, w) weighted by mask m (N, 1, H, W) resized to it (area)."""
    mk = F.adaptive_avg_pool2d(m, v.shape[-2:])
    return (v * mk).sum() / (mk.sum() + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="assets/polyhaven")
    ap.add_argument("--names", required=True, help="textures to train on (comma-separated)")
    ap.add_argument("--eval", default="", help="textures shown in the sample sheets (held-out ones welcome)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--dilations", default="", help="comma-separated 3 x 3 dilations (default refine.DILATIONS); "
                    "the halo is their sum")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--w-adv", type=float, default=1.0)
    ap.add_argument("--w-vgg", type=float, default=1.0)
    ap.add_argument("--w-id", type=float, default=2.0, help="weight of the layout hold (8 x 8 px averages)")
    ap.add_argument("--r1", type=float, default=1.0)
    ap.add_argument("--w-cut", type=float, default=0.0, help="selector: weight of the cut cost (image quilting's "
                    "rule): where the choice changes from one copy to another, how much the copies differ there, so cuts "
                    "run along joints and other places where the copies agree")
    ap.add_argument("--cut-eps", type=float, default=0.0, help="with --w-cut: a cost per px of cut whatever the copies "
                    "(no thin slivers of another copy)")
    ap.add_argument("--init-from", default="", help="model.pt to start from (same architecture)")
    ap.add_argument("--arch", default="refiner", choices=["refiner", "selector"], help="selector: choose between the "
                    "overlapping copies (refine.Selector) instead of correcting their blend")
    ap.add_argument("--w-ent", type=float, default=0.0, help="selector: weight of the entropy of the choice at the "
                    "seams (pushes it to take one copy per pixel instead of blending)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names = [n for n in a.names.split(",") if n]
    evals = [n for n in a.eval.split(",") if n]
    cache = os.path.join(a.out, "preps.pkl")
    preps = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    missing = [n for n in dict.fromkeys(names + evals) if n not in preps]
    if missing:
        t = time.time()
        with ProcessPoolExecutor(a.workers) as pool:
            preps.update(pool.map(load_prep, [(a.data, n) for n in missing]))
        pickle.dump(preps, open(cache, "wb"))
        print(f"patch settings for {len(missing)} textures in {time.time() - t:.0f}s", flush=True)
    print("lattices: " + ", ".join(f"{n} {len(p['lattice'])}v{'+lines' if any(p['lines']) else ''}" for n, p in preps.items())[:3000], flush=True)
    json.dump({"train": names, "eval": evals}, open(os.path.join(a.out, "names.json"), "w"), indent=1)
    pool = ProcessPoolExecutor(a.workers, initializer=_init, initargs=(preps,))   # before CUDA starts

    dev = pick_device(a.device)
    torch.manual_seed(0)
    dil = tuple(int(v) for v in a.dilations.split(",")) if a.dilations else DILATIONS
    model = (Selector(4, a.width, dil) if a.arch == "selector" else Refiner(4, a.width, dil)).to(dev)
    parts = a.arch == "selector"
    halo = model.halo
    disc = MultiScaleDisc(4, 32).to(dev)
    codes = torch.randn(len(names), 32, generator=torch.Generator().manual_seed(0)).to(dev)
    vgg = VGGSlicedLoss().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.5, 0.99))
    opt_d = torch.optim.Adam(disc.parameters(), lr=a.lr, betas=(0.5, 0.99))
    if a.init_from and not (a.resume and os.path.exists(os.path.join(a.out, "state.pt"))):
        model.load_state_dict(torch.load(a.init_from, map_location=dev)["state"])
        print(f"started from {a.init_from}", flush=True)
    start = 0
    st_path = os.path.join(a.out, "state.pt")
    if a.resume and os.path.exists(st_path):
        st = torch.load(st_path, map_location=dev)
        model.load_state_dict(st["model"]); disc.load_state_dict(st["disc"])
        opt.load_state_dict(st["opt"]); opt_d.load_state_dict(st["opt_d"]); start = st["step"]
        print(f"resumed at step {start}", flush=True)
    print(f"refiner: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, halo {halo} px; "
          f"{len(names)} textures", flush=True)

    def batch_jobs(step):
        r = random.Random(a.seed * 1_000_003 + step)
        idx = [r.randrange(len(names)) for _ in range(a.batch)]
        return idx, [pool.submit(sample, (names[k], a.seed, halo, a.crop, r.getrandbits(48), parts)) for k in idx]

    def save(step):
        cfg = {"width": a.width, "dilations": list(model.dilations), "ch": 4, "extra": getattr(model, "extra", 0), "arch": a.arch}
        torch.save({"state": model.state_dict(), "cfg": cfg, "step": step}, os.path.join(a.out, "model.pt"))
        torch.save({"model": model.state_dict(), "disc": disc.state_dict(), "opt": opt.state_dict(),
                    "opt_d": opt_d.state_dict(), "step": step}, st_path)

    @torch.no_grad()
    def sheet(step):
        rows = []
        model.eval()
        for n in evals[:8]:
            p = preps[n]
            inp = patch_input(p, a.seed, 10 ** 6 - halo, 10 ** 6 - halo, 256 + 2 * halo, 256 + 2 * halo, parts=parts)
            out = model(torch.from_numpy(inp.transpose(2, 0, 1).copy())[None].to(dev))[0, :3].permute(1, 2, 0).cpu().numpy()
            rows.append(np.concatenate([p["ex"][:256, :256, :3], inp[halo:-halo, halo:-halo, :3], out,
                                        np.repeat(inp[halo:-halo, halo:-halo, 4:5], 3, 2)], 1))
        model.train()
        if rows:
            Image.fromarray((np.concatenate(rows, 0) * 255 + 0.5).clip(0, 255).astype(np.uint8)).save(
                os.path.join(a.out, f"samples_{step:06d}.png"))

    pending = {s: batch_jobs(s) for s in range(start + 1, min(start + 4, a.steps) + 1)}
    t0 = time.time()
    if start == 0:
        sheet(0)
    for step in range(start + 1, a.steps + 1):
        idx, futs = pending.pop(step)
        if step + 3 <= a.steps:
            pending[step + 3] = batch_jobs(step + 3)
        pairs = [f.result() for f in futs]
        inp = torch.from_numpy(np.stack([p[0] for p in pairs])).to(dev).float()
        ref = torch.from_numpy(np.stack([p[1] for p in pairs])).to(dev)
        code = codes[torch.tensor(idx, device=dev)]
        if parts:
            out, sel = model(inp, with_select=True)
        else:
            out, sel = model(inp), None
        mid = inp[:, :4, halo:-halo, halo:-halo]
        ms = seam_mask(inp[:, 4:5, halo:-halo, halo:-halo])
        disc.requires_grad_(False)
        l_adv = (sum(masked_mean(F.softplus(-sc), ms) for sc in disc(out, code)) / len(disc.scales)
                 if a.w_adv else out.new_zeros(()))
        disc.requires_grad_(True)
        l_vgg = vgg.sw(vgg.feats(out[:, :3]), vgg.feats(ref[:, :3]))
        l_vh = vgg.sw(vgg.feats(out[:, 3:].expand(-1, 3, -1, -1)), vgg.feats(ref[:, 3:].expand(-1, 3, -1, -1)))
        l_id = ((F.avg_pool2d(out, 8) - F.avg_pool2d(mid, 8)).abs() * (1 - F.max_pool2d(ms, 8))).mean()
        l_ent = ((-(sel * torch.log(sel + 1e-8)).sum(1, keepdim=True) * ms).sum() / (ms.sum() + 1e-6)
                 if sel is not None and a.w_ent else out.new_zeros(()))
        if sel is not None and a.w_cut:
            v = inp[:, 5:21, halo:-halo, halo:-halo].unflatten(1, (4, 4))          # (N, 4 copies, 4 ch, h, w)
            diff = (v - out[:, None]).abs().mean(2) + a.cut_eps                     # (N, 4, h, w): copy vs result
            gx = (sel[..., :, 1:] - sel[..., :, :-1]).abs() * (diff[..., :, 1:] + diff[..., :, :-1])
            gy = (sel[..., 1:, :] - sel[..., :-1, :]).abs() * (diff[..., 1:, :] + diff[..., :-1, :])
            l_cut = (gx.sum(1, keepdim=True) * ms[..., :, 1:]).sum() / (ms.sum() + 1e-6) + \
                    (gy.sum(1, keepdim=True) * ms[..., 1:, :]).sum() / (ms.sum() + 1e-6)
        else:
            l_cut = out.new_zeros(())
        loss = a.w_adv * l_adv + a.w_vgg * (l_vgg + 0.5 * l_vh) + a.w_id * l_id + a.w_ent * l_ent + a.w_cut * l_cut
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        dacc = []
        if a.w_adv:
            r1 = 4 * a.r1 if step % 4 == 0 else 0.0
            real = ref.detach().requires_grad_(r1 > 0)
            sr, sf = disc(real, code), disc(out.detach(), code)
            l_d = sum(F.softplus(-x).mean() + masked_mean(F.softplus(y), ms) for x, y in zip(sr, sf)) / len(sr)
            if r1 > 0:
                g, = torch.autograd.grad(sum(x.mean((1, 2, 3)).sum() for x in sr), real, create_graph=True)
                l_d = l_d + r1 / 2 * g.pow(2).sum((1, 2, 3)).mean()
            opt_d.zero_grad(set_to_none=True); l_d.backward(); opt_d.step()
            with torch.no_grad():                # share of crops told apart, judging the fakes at their seams
                dacc = [0.5 * ((x.mean((1, 2, 3)) > 0).float().mean() + torch.stack(
                    [masked_mean(y[i:i + 1], ms[i:i + 1]) for i in range(len(y))]).lt(0).float().mean()).item()
                    for x, y in zip(sr, sf)]
        if step % 50 == 0 or step == 1:
            with torch.no_grad():
                l_v0 = vgg.sw(vgg.feats(mid[:, :3]), vgg.feats(ref[:, :3]))
            print(f"step {step:6d}  loss {loss.item():.4f} adv {l_adv.item():.3f} vgg {l_vgg.item():.4f} (patches {l_v0.item():.4f}) "
                  f"vggh {l_vh.item():.4f} id {l_id.item():.4f} ent {l_ent.item():.3f} cut {l_cut.item():.4f} dacc {'/'.join(f'{v:.2f}' for v in dacc)}  {time.time() - t0:5.0f}s", flush=True)
        if step % 250 == 0 or step == a.steps:
            save(step)
        if step % 500 == 0 or step == a.steps:
            sheet(step)
    print("=== finished", flush=True)


if __name__ == "__main__":
    main()
