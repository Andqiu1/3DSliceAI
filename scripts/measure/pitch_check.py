"""Does a model reproduce the regular structure (brick courses, tile joints, plank edges) of its exemplar?

    python scripts/measure/pitch_check.py runs/a/model.pt runs/b/model.pt ...
    python scripts/measure/pitch_check.py runs/a/model.pt --unseen --vgg      # every texture of --data the model never trained on

For every texture of the checkpoint's train and held-out lists whose exemplar has a pitch (texsynth.pitch.estimate):
encode the exemplar, generate 1024 px, estimate the pitch of the generated image the same way, and compare per axis.
Reported per model, over the axes where the exemplar has a STRONG pitch:
  found    share of axes where the generated image has a pitch (strong or weak) within 10% of the exemplar's
  missing  share where the generated image has no pitch at all
  wrong    share where it has a pitch that differs by more than 10% (including multiples)
and over the axes where the exemplar has NO pitch: how often the generated image invents a strong one.
Textures that were held out of training are marked HOLD.  With --unseen, every texture of --data that is not in the
first checkpoint's training list is tested (all of them also for invented structure).  With --vgg, also the VGG
distance of a 512 px crop to the exemplar, over the floor (two crops of the exemplar itself), as in eval_universal.py,
and the mean colour error.  With --color-match, the per-texture colour correction of texsynth.color is applied.
"""
import argparse, json, os, sys
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from texsynth import checkpoint
from texsynth.device import pick_device, use_exact_gpu_math
from texsynth.loss import VGGSlicedLoss
from texsynth.maps import exemplar_height, load_height
from texsynth.patches import extend
from texsynth.pitch import estimate, lattice_params
from texsynth.region import generate_region
from texsynth.flow import flow_params_for
from texsynth.color import color_transform


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+", help="model.pt files; the word patches among them tests the exemplar patches (texsynth.patches)")
    ap.add_argument("--data", default="assets/polyhaven")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--none-sample", type=int, default=6, help="how many exemplars without a pitch to test for invented structure")
    ap.add_argument("--unseen", action="store_true", help="test every texture of --data the first checkpoint did not train on")
    ap.add_argument("--vgg", action="store_true", help="also report the VGG distance over the floor")
    ap.add_argument("--color-match", action="store_true", help="apply the per-texture colour correction (texsynth.color)")
    a = ap.parse_args()
    dev = pick_device(a.device); use_exact_gpu_math()
    vgg = VGGSlicedLoss().to(dev)

    models = [c for c in a.ckpts if c != "patches"]
    if not models:
        ap.error("name at least one checkpoint: the lists of textures come from the holdout.json beside the first one")
    first = json.load(open(os.path.join(os.path.dirname(models[0]), "holdout.json")))
    names = [(n, True) for n in first["holdout"]] + [(n, False) for n in first["train"]]
    if a.unseen:
        import glob
        train = set(first["train"])
        names = [(os.path.basename(p)[:-9], True) for p in sorted(glob.glob(os.path.join(a.data, "*_diff.png")))
                 if os.path.basename(p)[:-9] not in train]
    exemplars, est_ex = {}, {}
    for n, _ in names:
        p = os.path.join(a.data, f"{n}_diff.png")
        if os.path.exists(p):
            exemplars[n] = np.asarray(Image.open(p).convert("RGB"))
            est_ex[n] = estimate(exemplars[n].astype(np.float64) / 255)
    structured = [n for n, _ in names if n in est_ex and any(est_ex[n][ax]["kind"] != "none" for ax in "xy")]
    plain = [n for n, _ in names if n in est_ex and n not in structured]
    plain = plain if a.unseen else plain[:a.none_sample]
    held = dict(names)
    print(f"{len(structured)} textures with a pitch, {len(plain)} without (tested for invented structure)\n", flush=True)

    summary = {}
    for ck in a.ckpts:
        if ck == "patches":                       # exemplar patches on a hashed grid (texsynth.patches)
            model = None
        else:
            model, _, seed = checkpoint.load(ck, dev)
            stored_flow = torch.load(ck, map_location="cpu", weights_only=False).get("flow_params")
            enc = checkpoint.load_encoder(ck, dev); enc._vgg = [vgg]
        found = missing = wrong = total = invented = nplain = 0
        rows, ratios, colerr = [], {"structured": [], "plain": []}, []
        for n in structured + plain:
            ex = exemplars[n]
            exf = torch.from_numpy(ex.copy()).permute(2, 0, 1).float() / 255.0
            if model is None:
                eh = exemplar_height(load_height(os.path.join(a.data, f"{n}_disp.png"))).numpy().astype(np.float32)
                if eh.shape != ex.shape[:2]:
                    eh = np.asarray(Image.fromarray(eh, mode="F").resize(ex.shape[1::-1], Image.BILINEAR))
                g = (extend(ex.astype(np.float32) / 255.0, eh, 1234, 0, 0, a.size, a.size)[..., :3] * 255 + 0.5).astype(np.uint8)
            else:
                lp = lattice_params(ex.astype(np.float64) / 255) if model.cfg.plattice else None
                code = enc.encode(exf).to(dev)
                fp = flow_params_for(model, stored_flow, n, ex.astype(np.float64) / 255)
                ct = color_transform(model, seed, ex, code=code, lattice_params=lp, device=dev, flow_params=fp) if a.color_match else None
                g = generate_region(model, seed, 0, 0, a.size, a.size, device=dev, code=code, lattice_params=lp, color=ct,
                                    flow_params=fp)[..., :3]
            colerr.append(np.abs(g.reshape(-1, 3).mean(0) - ex.reshape(-1, 3).mean(0)).mean() / 255)
            eg = estimate(g.astype(np.float64) / 255)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()          # shapes vary per texture: without this the cache grows to tens of GB
            if a.vgg:
                with torch.no_grad():
                    gt = torch.from_numpy(g.copy()).permute(2, 0, 1).float()[None].to(dev) / 255.0
                    ra = exf[None, :, :512, :512].to(dev)
                    rb = torch.roll(exf, (300, 300), (1, 2))[None, :, :512, :512].to(dev)
                    ratios["plain" if n in plain else "structured"].append(vgg(gt[..., :512, :512], ra).item() / max(vgg(rb, ra).item(), 1e-9))
            cells = []
            for ax in "xy":
                e, q = est_ex[n][ax], eg[ax]
                if n in plain:
                    nplain += 1; invented += q["kind"] == "strong"
                    continue
                if e["kind"] != "strong":
                    continue
                total += 1
                if q["kind"] == "none":
                    missing += 1; cells.append(f"{ax} {e['pitch']:.0f} -> none")
                elif abs(np.log(q["pitch"] / e["pitch"])) < 0.10:
                    found += 1; cells.append(f"{ax} {e['pitch']:.0f} -> {q['pitch']:.0f} ok")
                else:
                    wrong += 1; cells.append(f"{ax} {e['pitch']:.0f} -> {q['pitch']:.0f} WRONG")
            if cells:
                rows.append(f"  {n + (' HOLD' if held[n] else ''):36s} " + "; ".join(cells))
        print(f"== {ck}")
        print("\n".join(rows))
        summary[ck] = (found, missing, wrong, total, invented, nplain)
        print(f"   found {found}/{total}, missing {missing}, wrong pitch {wrong}; invented strong structure on {invented}/{nplain} plain axes", flush=True)
        if a.vgg:
            print("   VGG distance / floor, median: " + ", ".join(f"{k} {np.median(v):.1f} ({len(v)} textures)" for k, v in ratios.items() if v)
                  + f"; mean colour error, median {np.median(colerr):.3f}, mean {np.mean(colerr):.3f}", flush=True)
        print()
    print("summary (strong exemplar axes: found / missing / wrong of total; invented on plain textures)")
    for ck, (f, m, w, t, i, p) in summary.items():
        print(f"  {os.path.dirname(ck)[-30:]:32s} {f:3d} / {m:3d} / {w:3d} of {t}   invented {i}/{p}")


if __name__ == "__main__":
    main()
