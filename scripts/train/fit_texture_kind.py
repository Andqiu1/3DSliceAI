"""Fit the regular / irregular detector (texsynth.texture_kind) on the labels in assets/labels/texture_kind.json, report its
10-fold cross-validated accuracy (folds by texture), and save it.

usage: python scripts/train/fit_texture_kind.py [--out models/texture_kind/texture_kind.pt]
"""
import argparse, json, os, random, sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from texsynth.device import pick_device                                      # noqa: E402
from texsynth.loss import VGGSlicedLoss                                       # noqa: E402
from texsynth.texture_kind import features, fit, regular_probability          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="assets/labels/texture_kind.json")
    ap.add_argument("--data", default="assets/polyhaven")
    ap.add_argument("--out", default="models/texture_kind/texture_kind.pt")
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    lab = json.load(open(a.labels))
    names = [n for n in lab["regular"] + lab["irregular"] if os.path.exists(os.path.join(a.data, f"{n}_diff.png"))]
    y = torch.tensor([1.0 if n in lab["regular"] else 0.0 for n in names])
    dev = pick_device(a.device)
    vgg = VGGSlicedLoss().to(dev).eval()
    X = torch.stack([features(np.asarray(Image.open(os.path.join(a.data, f"{n}_diff.png")).convert("RGB"), np.float32) / 255,
                              vgg, dev) for n in names])
    idx = list(range(len(names)))
    random.Random(0).shuffle(idx)
    pred = torch.zeros(len(names))
    for k in range(10):
        te = idx[k::10]
        tr = [i for i in idx if i not in set(te)]
        det = fit(X[tr], y[tr], a.lam)
        for i in te:
            pred[i] = regular_probability(det, X[i])
    wrong = [(names[i], round(float(pred[i]), 2)) for i in range(len(names)) if (pred[i] > 0.5) != (y[i] > 0.5)]
    print(f"{len(names)} textures, cross-validated accuracy {1 - len(wrong) / len(names):.3f}")
    print("wrong (probability of regular):", wrong)
    det = fit(X, y, a.lam)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({**det, "lam": a.lam, "n": len(names)}, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
