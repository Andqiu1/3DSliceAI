"""How well does a universal model handle textures it never trained on?

    python scripts/eval_universal.py runs/universal/model.pt --out runs/universal/eval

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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from texsynth import checkpoint
from texsynth.data import map_path
from texsynth.device import pick_device, use_exact_gpu_math
from texsynth.loss import VGGSlicedLoss
from texsynth.region import generate_region
from repetition import scale_profile, lattice_spike


def load_f(path):
    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy()).permute(2, 0, 1).float() / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--data", default="assets/polyhaven")
    ap.add_argument("--extra", default="trail", help="comma-separated assets/<name>_diff.png names also tested")
    ap.add_argument("--code", default=None, help="a fit_*.pt checkpoint: use its fitted codes instead of the encoder's")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--size", type=int, default=1024)
    a = ap.parse_args()
    dev = pick_device(a.device); use_exact_gpu_math()
    model, codes, seed = checkpoint.load(a.ckpt, dev)
    enc = checkpoint.load_encoder(a.ckpt, dev)
    vgg = VGGSlicedLoss().to(dev); enc._vgg = [vgg]
    hold = json.load(open(os.path.join(os.path.dirname(a.ckpt), "holdout.json")))["holdout"]
    items = [(n, os.path.join(a.data, f"{n}_diff.png")) for n in hold]
    items += [(n, map_path(n, "diff")) for n in filter(None, a.extra.split(","))]
    pat = lambda p: np.array([v for (_, v) in p.values()])
    rows, tiles = [], []
    torch.manual_seed(0)
    for n, path in items:
        ex = load_f(path)
        code = enc.encode(ex).to(dev) if a.code is None else checkpoint.load(a.code, dev)[1][n]
        g = generate_region(model, seed, 0, 0, a.size, a.size, device=dev, code=code)
        gt = torch.from_numpy(g.copy()).permute(2, 0, 1).float()[None].to(dev) / 255.0
        ref_a, ref_b = ex[None, :, :512, :512].to(dev), torch.roll(ex, (300, 300), (1, 2))[None, :, :512, :512].to(dev)
        d_gen = vgg(gt[..., :512, :512], ref_a).item()
        d_floor = vgg(ref_b, ref_a).item()                      # two crops of the exemplar itself
        col = float(np.abs(g.reshape(-1, 3).mean(0) / 255.0 - ex.flatten(1).mean(1).numpy()).mean())
        pr, pg = pat(scale_profile((ex.permute(1, 2, 0).numpy() * 255).astype(np.uint8))), pat(scale_profile(g))
        rows.append((n, d_gen, d_floor, col, float(pg.mean()), float(pr.mean()), max(lattice_spike(g).values())))
        t = Image.new("RGB", (1024, 512))
        t.paste(Image.fromarray((ex[:, :512, :512].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)), (0, 0))
        t.paste(Image.fromarray(g[:512, :512]), (512, 0)); tiles.append(t)
    print(f"{'texture':26s} {'VGG dist':>9s} {'floor':>7s} {'ratio':>6s} {'colour err':>10s} {'patchy gen/real':>16s} {'spike':>6s}")
    for n, d, f, c, pg, pr, sp in rows:
        print(f"{n:26s} {d:9.4f} {f:7.4f} {d / max(f, 1e-9):6.1f} {c:10.3f} {pg:8.2f}/{pr:<7.2f} {sp:6.1f}")
    m = np.array([[r[1], r[2], r[3]] for r in rows])
    print(f"mean VGG dist {m[:, 0].mean():.4f} (floor {m[:, 1].mean():.4f}), mean colour error {m[:, 2].mean():.3f}")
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
