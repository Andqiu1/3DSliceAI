"""Export the crack network for the page's cutting demo (pages/assets/cracks.js).

    python scripts/web/export_cracks_web.py models/crack_net/model.pt

Writes model.json (layers, offsets, brightness range of each material) and model.bin: float16 weights,
every convolution as PyTorch stores it, then the biases.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from texsynth import cracks as C
from texsynth.solid import _CZ

LAYERS = ("inp", "down1", "mid1", "down2", "body1", "body2", "body3", "up1", "up2", "up3", "out")


def main():
    ap = argparse.ArgumentParser(description="Export the crack network for the page's cutting demo.")
    ap.add_argument("ckpt")
    ap.add_argument("--out", default=os.path.join(ROOT, "pages", "assets", "cracks"))
    a = ap.parse_args()
    model = C.Cracks.load(a.ckpt)
    weights, biases, ops, at_w, at_b = [], [], {}, 0, 0
    for name in LAYERS:
        layer = getattr(model.net, name)
        w, b = layer.weight.detach().numpy(), layer.bias.detach().numpy()
        ops[name] = {"cin": w.shape[1], "cout": w.shape[0], "w": at_w, "b": at_b}
        weights.append(w.ravel())
        biases.append(b)
        at_w, at_b = at_w + w.size, at_b + b.size
    data = np.concatenate(weights + biases).astype(np.float16)
    if not np.isfinite(data).all():
        raise SystemExit("a weight does not fit in float16")
    os.makedirs(a.out, exist_ok=True)
    data.tofile(os.path.join(a.out, "model.bin"))
    z = int(_CZ)
    manifest = {"widths": list(model.net.widths), "likely": model.meta["likely"], "disorder": C.DISORDER, "vein": C.VEIN,
                "luminance": {k: [float(v) for v in pair] for k, pair in model.meta["luminance"].items()},
                "params": model.net.n_params(), "biasAt": at_w, "hashZ": [z >> 32, z & 0xFFFFFFFF], "ops": ops}
    with open(os.path.join(a.out, "model.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, separators=(",", ":"))
    print(f"{a.out}: {manifest['params']:,} parameters, {data.nbytes / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
