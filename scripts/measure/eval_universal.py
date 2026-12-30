"""How well does a universal model handle textures it never trained on?

    python scripts/measure/eval_universal.py runs/universal/model.pt --out runs/universal/eval

For each held-out texture (from <ckpt dir>/holdout.json) plus any --extra names (e.g. trail): encode the
exemplar, generate 1024 px, and report: VGG sliced-Wasserstein distance to the exemplar (the training
loss, lower is closer; compared with the distance between two different crops of the exemplar itself,
which is the floor), mean colour error, crack/structure-size variety (patchiness) against the exemplar,
lattice spike.  Writes a montage: exemplar | generated, side by side.
"""
import argparse, json, os, sys
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from texsynth import checkpoint
from texsynth.data import map_path
from texsynth.device import pick_device, use_exact_gpu_math
from texsynth.loss import VGGSlicedLoss
from texsynth.pitch import lattice_params
from texsynth.region import generate_region
from repetition import scale_profile, lattice_spike
from scale_check import luminance, radial_autocorr, first_below


def load_f(path):  # exemplar as float (3, H, W)
    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy()).permute(2, 0, 1).float() / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--data", default="assets/polyhaven")
    ap.add_argument("--extra", default="trail", help="comma-separated assets/materials/<name>_diff.png names also tested")
    ap.add_argument("--train", type=int, default=0, help="also test this many (evenly spaced) training textures")
    ap.add_argument("--code", default=None, help="a fit_*.pt checkpoint: use its fitted codes instead of the encoder's")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--size", type=int, default=1024)
    a = ap.parse_args()
    dev = pick_device(a.device); use_exact_gpu_math()
    model, _, seed = checkpoint.load(a.ckpt, dev)
    enc = checkpoint.load_encoder(a.ckpt, dev)
    vgg = VGGSlicedLoss().to(dev); enc._vgg = [vgg]
    hj = json.load(open(os.path.join(os.path.dirname(a.ckpt), "holdout.json")))
    hold = hj["holdout"]
    items = [(n, os.path.join(a.data, f"{n}_diff.png")) for n in hold]
    tr = [n for n in hj["train"] if os.path.exists(os.path.join(a.data, f"{n}_diff.png"))]
    if a.train:
        items += [(n + " *", os.path.join(a.data, f"{n}_diff.png")) for n in tr[::max(1, len(tr) // a.train)][:a.train]]
    items += [(n, map_path(n, "diff")) for n in filter(None, a.extra.split(","))]
    pat = lambda p: np.array([v for (_, v) in p.values()])
    rows, tiles = [], []
    fitted = checkpoint.load(a.code, dev)[1] if a.code else None       # read once, not once a texture
    torch.manual_seed(0)
    for n, path in items:
        ex = load_f(path)
        # A trailing ' *' marks a texture the model was trained on; a fitted code is stored under the plain name.
        code = enc.encode(ex).to(dev) if fitted is None else fitted[n.removesuffix(" *")]
        lp = lattice_params(ex.permute(1, 2, 0).numpy().astype(np.float64)) if model.cfg.plattice else None
        if lp:
            print(f"  {n:28s} lattice params: pitch {lp[0]:.0f} x {lp[1]:.0f}, bond {lp[2]:.2f}, vert {lp[3]}, strength {lp[4]:.1f}/{lp[5]:.1f}")
        g = generate_region(model, seed, 0, 0, a.size, a.size, device=dev, code=code, lattice_params=lp)[..., :3]
        gt = torch.from_numpy(g.copy()).permute(2, 0, 1).float()[None].to(dev) / 255.0
        ref_a, ref_b = ex[None, :, :512, :512].to(dev), torch.roll(ex, (300, 300), (1, 2))[None, :, :512, :512].to(dev)
        d_gen = vgg(gt[..., :512, :512], ref_a).item()
        d_floor = vgg(ref_b, ref_a).item()                      # two crops of the exemplar itself
        col = float(np.abs(g.reshape(-1, 3).mean(0) / 255.0 - ex.flatten(1).mean(1).numpy()).mean())
        pr, pg = pat(scale_profile((ex.permute(1, 2, 0).numpy() * 255).astype(np.uint8))), pat(scale_profile(g))
        ex8 = (ex.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        qr, qg = radial_autocorr(luminance(ex8[:a.size, :a.size])), radial_autocorr(luminance(g))
        sz = (first_below(qr, 0.5), first_below(qg, 0.5), first_below(qr, 0.1), first_below(qg, 0.1))
        rows.append((n, d_gen, d_floor, col, float(pg.mean()), float(pr.mean()), max(lattice_spike(g).values()), sz))
        t = Image.new("RGB", (1024, 512))
        t.paste(Image.fromarray((ex[:, :512, :512].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)), (0, 0))
        t.paste(Image.fromarray(g[:512, :512]), (512, 0)); tiles.append(t)
    print(f"{'texture':28s} {'VGG dist':>9s} {'floor':>7s} {'ratio':>6s} {'colour err':>10s} {'patchy gen/real':>16s} {'spike':>6s}  {'L50 gen/real':>12s} {'L10 gen/real':>12s}")
    for n, d, f, c, pg, pr, sp, sz in rows:
        print(f"{n:28s} {d:9.4f} {f:7.4f} {d / max(f, 1e-9):6.1f} {c:10.3f} {pg:8.2f}/{pr:<7.2f} {sp:6.1f}  {sz[1]:5.0f}/{sz[0]:<6.0f} {sz[3]:5.0f}/{sz[2]:<6.0f}")
    for tag, sel in (("unseen", [r for r in rows if not r[0].endswith(" *")]), ("trained", [r for r in rows if r[0].endswith(" *")])):
        if not sel:
            continue
        m = np.array([[r[1], r[2], r[3]] for r in sel])
        l10 = np.array([[r[7][3], r[7][2]] for r in sel])
        print(f"{tag:8s} mean VGG dist {m[:, 0].mean():.4f} (floor {m[:, 1].mean():.4f}), colour error {m[:, 2].mean():.3f}, "
              f"structure size L10 gen/real: median {np.median(l10[:, 0]):.0f}/{np.median(l10[:, 1]):.0f} px, "
              f"log-ratio mean |.| {np.abs(np.log((l10[:, 0] + 1) / (l10[:, 1] + 1))).mean():.2f}")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        cols = 2
        sheet = Image.new("RGB", (1024 * cols, 512 * -(-len(tiles) // cols)))
        for i, t in enumerate(tiles):
            sheet.paste(t, (1024 * (i % cols), 512 * (i // cols)))
        sheet.resize((sheet.width // 2, sheet.height // 2)).save(os.path.join(a.out, "heldout.png"))
        print("wrote", os.path.join(a.out, "heldout.png"), "(exemplar | generated, 512 px crops at half size)")


if __name__ == "__main__":
    main()
