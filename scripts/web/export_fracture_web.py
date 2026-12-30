"""Export the fracture network for the page's cutting demo (pages/assets/fracture.js).

    python scripts/web/export_fracture_web.py models/fracture_net/model.pt

Writes model.json (layers, offsets, brightness range of each material) and model.bin: float16 weights,
each convolution packed four channels per texel in the order the WebGL shaders read them, then the biases.
"""
import argparse, json, os, sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_web import pack_conv
from texsynth.fracnet import Fracture
from texsynth.solid import _CZ


def main():
    ap = argparse.ArgumentParser(description="Export the fracture network for the page's cutting demo.")
    ap.add_argument("ckpt")
    ap.add_argument("--out", default=os.path.join(ROOT, "pages", "assets", "fracture"))
    a = ap.parse_args()
    fracture = Fracture.load(a.ckpt)
    net, meta = fracture.net, fracture.meta
    if net.depth % 4 or any(c % 4 for c in net.widths):
        raise SystemExit("the page needs a slab depth and layer widths that are multiples of 4")
    layers = {"inp": net.inp, "down1": net.down1, "mid": net.mid, "down2": net.down2, "up1": net.up1, "up2": net.up2,
              "out": net.out, **{f"body{k}": layer for k, layer in enumerate(net.body)}}
    weights, biases, ops, at_w, at_b = [], [], {}, 0, 0
    for name, layer in layers.items():
        w, b = layer.weight.detach().numpy(), layer.bias.detach().numpy()
        packed = pack_conv(w, 3)
        ops[name] = {"cin": w.shape[1], "cout": w.shape[0], "w": at_w, "b": at_b}
        weights.append(packed)
        biases.append(b)
        at_w, at_b = at_w + packed.size, at_b + b.size
    data = np.concatenate(weights + biases).astype(np.float16)
    if not np.isfinite(data).all():
        raise SystemExit("a weight does not fit in float16")
    os.makedirs(a.out, exist_ok=True)
    data.tofile(os.path.join(a.out, "model.bin"))
    z = int(_CZ)
    manifest = {"depth": net.depth, "dilations": list(net.dilations), "params": net.n_params(), "ops": ops, "biasAt": at_w,
                "luminance": meta["luminance"], "disorder": meta["disorder"], "polish": meta.get("polish", 50),
                "steps": meta["step"], "heldOut": meta["held_out"], "hashZ": [z >> 32, z & 0xFFFFFFFF]}
    with open(os.path.join(a.out, "model.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"{net.n_params():,} parameters, {data.nbytes / 1e6:.1f} MB, wrote {a.out}")


if __name__ == "__main__":
    main()
