"""Fit one texture's code with the universal generator frozen, starting from the encoder's guess.

    python scripts/train/fit_code.py runs/universal/model.pt --names whitewashed_brick,factory_brick --steps 400

Shows how much of the gap to an exemplar is the encoder's fault (the fitted code closes it) and how much is
the generator's (it stays).  For each texture prints the VGG distance of a 512 px generated crop to the
exemplar, over the floor (two crops of the exemplar itself), with the encoder's code and with the fitted code,
and writes a montage exemplar | encoder code | fitted code to --out.  The loss is the training loss of
train_universal.py (VGG sliced Wasserstein, colour statistics, spectrum, patchiness, autocorrelation).
"""
import argparse, json, os, random, sys, time
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from texsynth import checkpoint
from texsynth.device import pick_device, use_exact_gpu_math
from texsynth.loss import VGGSlicedLoss, spectrum_loss, patchiness_loss, color_stats_loss, autocorr_loss
from texsynth.pitch import lattice_params
from texsynth.region import generate_region
from train import noise_batch, random_align, ALIGN


def vgg_ratio(vgg, g, exf, dev):
    with torch.no_grad():
        gt = torch.from_numpy(g.copy()).permute(2, 0, 1).float()[None].to(dev) / 255.0
        ra = exf[None, :, :512, :512].to(dev)
        rb = torch.roll(exf, (300, 300), (1, 2))[None, :, :512, :512].to(dev)
        return vgg(gt[..., :512, :512], ra).item() / max(vgg(rb, ra).item(), 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--names", default="", help="comma-separated texture names (default: the checkpoint's held-out list)")
    ap.add_argument("--data", default="assets/polyhaven")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--w-ac", type=float, default=2.0)
    ap.add_argument("--ac-lag", type=int, default=120)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = pick_device(a.device); use_exact_gpu_math()
    out = a.out or os.path.join(os.path.dirname(a.ckpt), "fit_code")
    os.makedirs(out, exist_ok=True)
    model, _, seed = checkpoint.load(a.ckpt, dev)
    model.eval().requires_grad_(False)
    vgg = VGGSlicedLoss().to(dev)
    enc = checkpoint.load_encoder(a.ckpt, dev); enc._vgg = [vgg]
    names = a.names.split(",") if a.names else json.load(open(os.path.join(os.path.dirname(a.ckpt), "holdout.json")))["holdout"]
    rows, results = [], {}
    for n in names:
        t0 = time.time()
        ex = np.asarray(Image.open(os.path.join(a.data, f"{n}_diff.png")).convert("RGB"))
        exf = torch.from_numpy(ex.copy()).permute(2, 0, 1).float() / 255.0
        lp = lattice_params(ex.astype(np.float64) / 255) if model.cfg.plattice else None
        with torch.no_grad():
            code0 = enc.encode(exf).to(dev).reshape(1, -1)
        code = code0.clone().requires_grad_(True)
        opt = torch.optim.Adam([code], lr=a.lr)
        r = random.Random(7)
        n_out = a.patch - ALIGN
        H, W = ex.shape[:2]
        for step in range(a.steps):
            z, c, st = noise_batch(model, seed, a.batch, a.patch, r, "cpu", plattices=[lp] * a.batch if lp is not None else None,
                                   with_stages=True)
            st = None if st is None else [t.to(dev) for t in st]
            gen = model(z.to(dev), code.expand(a.batch, -1), stages=st)[:, :3, c:c + a.patch, c:c + a.patch]
            gen = random_align(gen, r)
            ys, xs = [r.randrange(H - n_out) for _ in range(a.batch)], [r.randrange(W - n_out) for _ in range(a.batch)]
            ref = torch.stack([exf[:, y:y + n_out, x:x + n_out] for y, x in zip(ys, xs)]).to(dev)
            loss = (vgg(gen, ref) + color_stats_loss(gen, ref) + 0.02 * spectrum_loss(gen, ref)
                    + 0.3 * patchiness_loss(gen, ref) + a.w_ac * autocorr_loss(gen, ref, a.ac_lag))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        g0 = generate_region(model, seed, 0, 0, 512, 512, device=dev, code=code0, lattice_params=lp)[..., :3]
        g1 = generate_region(model, seed, 0, 0, 512, 512, device=dev, code=code.detach(), lattice_params=lp)[..., :3]
        v0, v1 = vgg_ratio(vgg, g0, exf, dev), vgg_ratio(vgg, g1, exf, dev)
        c0 = np.abs(g0.reshape(-1, 3).mean(0) - ex.reshape(-1, 3).mean(0)).mean() / 255
        c1 = np.abs(g1.reshape(-1, 3).mean(0) - ex.reshape(-1, 3).mean(0)).mean() / 255
        moved = (code.detach() - code0).norm().item() / max(code0.norm().item(), 1e-9)
        results[n] = dict(vgg_encoder=v0, vgg_fitted=v1, color_encoder=float(c0), color_fitted=float(c1), code_moved=moved)
        print(f"{n:32s} VGG/floor encoder {v0:6.1f} -> fitted {v1:6.1f}   mean colour error {c0:.3f} -> {c1:.3f}   "
              f"code moved {moved:.2f}   {time.time() - t0:.0f}s", flush=True)
        P = 256
        row = Image.new("RGB", (3 * P, P + 16), (20, 20, 20))
        for i, im in enumerate((ex[:512, :512], g0, g1)):
            row.paste(Image.fromarray(im).resize((P, P), Image.LANCZOS), (i * P, 0))
        ImageDraw.Draw(row).text((4, P + 2), f"{n}: exemplar | encoder code ({v0:.1f}) | fitted code ({v1:.1f})", fill=(255, 255, 255))
        rows.append(row)
    sheet = Image.new("RGB", (3 * 256, len(rows) * 272))
    for i, rw in enumerate(rows):
        sheet.paste(rw, (0, i * 272))
    sheet.save(os.path.join(out, "fit_code.png"))
    json.dump(results, open(os.path.join(out, "fit_code.json"), "w"), indent=1)
    v0 = [r_["vgg_encoder"] for r_ in results.values()]; v1 = [r_["vgg_fitted"] for r_ in results.values()]
    print(f"median VGG/floor: encoder {np.median(v0):.1f}, fitted {np.median(v1):.1f}  ({len(results)} textures)")


if __name__ == "__main__":
    main()
