"""Export what an Unreal Engine test project needs: networks as ONNX, ground pictures, blocks as volume slices.

    python scripts/unreal/export_unreal.py --out C:/Users/<you>/UnrealProjects/3DSliceAI_import

Keep --out outside the repo: the pictures are large. See docs/unreal-engine.md for how each file is used.

  onnx/texture_<material>.onnx   the shared texture network with that material's 64 numbers folded into its
                                 weights: noise (1, 40, h, w) in, color (1, 3, H, W) out
  onnx/fracture.onnx             the fracture network (log toughness in, break height out), without the polish
  onnx/test_noise_*.bin, test_color_*.png
                                 one square's noise (float32, little endian, 1 x 40 x h x w) and the color it
                                 gives, to check a C++ port of the hashed noise
  ground/<material>_<size>.png   generated ground color at a far-away offset
  volumes/<block>_volume.png     each 3D block as its 160 slices of 224 x 160 in a 16 x 10 grid, lossless, for
                                 Unreal's "Create Volume Texture"
  export_report.json             ONNX against PyTorch, shapes, the test square's windows, timings
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from texsynth.checkpoint import load
from texsynth.fracnet import Fracture
from texsynth.noise import build_input
from texsynth.region import generate_region


class Folded(nn.Module):
    """The generator for one material: each FiLM scale and shift folded into its convolution."""

    def __init__(self, g, code):
        super().__init__()
        self.layers, self.kinds = nn.ModuleList(), []
        k, ch = 0, None
        for m in g.body:
            if isinstance(m, nn.Conv2d):
                scale, shift = g.film[k](code[None]).chunk(2, dim=1)
                scale, shift = 1 + scale[0], shift[0]
                c = nn.Conv2d(m.in_channels, m.out_channels, 3, dilation=m.dilation, padding=0)
                c.weight.copy_(m.weight * scale[:, None, None, None])
                c.bias.copy_(m.bias * scale + shift)
                self.layers.append(c); self.kinds.append("conv"); k += 1; ch = m.out_channels
            elif isinstance(m, nn.Upsample):
                self.layers.append(nn.Upsample(scale_factor=2, mode="nearest")); self.kinds.append("up")
            else:                                     # the fixed binomial blur, as a plain depthwise convolution
                b = nn.Conv2d(ch, ch, 3, groups=ch, bias=False, padding=0)
                b.weight.copy_(m.k.expand(ch, 1, 3, 3))
                self.layers.append(b); self.kinds.append("blur")
        self.out = g.out

    def forward(self, z):
        x = z
        for kind, m in zip(self.kinds, self.layers):
            x = m(x)
            if kind == "conv":
                x = F.silu(x)
        return torch.sigmoid(self.out(x))


def to_uint8(a):
    return np.floor(np.clip(a, 0, 1) * 255 + 0.5)


def main():
    ap = argparse.ArgumentParser(description="Export networks, ground pictures and blocks for Unreal Engine.")
    ap.add_argument("--out", required=True, help="folder to write, outside the repo")
    ap.add_argument("--materials", nargs="*", default=["desert_sand", "soil", "dark_rock", "marble"])
    ap.add_argument("--ground", type=int, default=2048, help="side of each ground picture in pixels (0: none)")
    ap.add_argument("--at", type=int, nargs=2, default=(1_000_000, -2_000), metavar=("X", "Y"),
                    help="where on the endless texture the ground pictures start")
    a = ap.parse_args()
    import onnxruntime as ort

    for d in ("onnx", "ground", "volumes"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    torch.set_grad_enabled(False)
    model, codes, seed = load(os.path.join(ROOT, "models", "shared_7tex", "model.pt"))
    cfg = model.cfg
    x0, y0 = a.at
    report = {}

    for name in a.materials:
        f = Folded(model, codes[name]).eval()
        ax0, ax1 = model.in_range(x0, x0 + 256)
        ay0, ay1 = model.in_range(y0, y0 + 256)
        z = build_input(cfg.noise_ch, cfg.coarse, seed, ax0, ay0, ax1 - ax0, ay1 - ay0)[None]
        ref = model(z, codes[name][None]).numpy()
        path = os.path.join(a.out, "onnx", f"texture_{name}.onnx")
        torch.onnx.export(f, z, path, input_names=["noise"], output_names=["color"], opset_version=17, dynamo=False,
                          dynamic_axes={"noise": {2: "h", 3: "w"}, "color": {2: "H", 3: "W"}})
        got = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"noise": z.numpy()})[0]
        report[name] = {"onnx_max_diff": float(np.abs(got - ref).max()),
                        "onnx_uint8_values_off": int((to_uint8(got) != to_uint8(ref)).sum()),
                        "input_shape": list(z.shape), "output_shape": list(got.shape)}
        if name == a.materials[0]:
            z.numpy().astype("<f4").tofile(os.path.join(a.out, "onnx", f"test_noise_{name}.bin"))
            Image.fromarray(to_uint8(ref)[0].transpose(1, 2, 0).astype(np.uint8)).save(
                os.path.join(a.out, "onnx", f"test_color_{name}.png"))
            report["test_square"] = {"material": name, "seed": seed, "noise_window": [ax0, ay0, ax1 - ax0, ay1 - ay0],
                                     "color_window": [model.out_range(ax0, ax1)[0], model.out_range(ay0, ay1)[0],
                                                      got.shape[3], got.shape[2]]}
        if a.ground:
            t = time.perf_counter()
            img = generate_region(model, seed, x0, y0, a.ground, a.ground, tile=512, code=codes[name])
            Image.fromarray(img).save(os.path.join(a.out, "ground", f"{name}_{a.ground}.png"))
            report[name]["ground_seconds"] = round(time.perf_counter() - t, 1)
        print(name, report[name], flush=True)

    fr = Fracture.load(os.path.join(ROOT, "models", "fracture_net", "model.pt"))
    torch.onnx.export(fr.net, torch.randn(1, fr.depth, 128, 128), os.path.join(a.out, "onnx", "fracture.onnx"),
                      opset_version=17, dynamo=False, input_names=["log_toughness"], output_names=["height"],
                      dynamic_axes={"log_toughness": {2: "H", 3: "W"}, "height": {1: "H", 2: "W"}})

    index = json.load(open(os.path.join(ROOT, "pages", "assets", "cut", "index.json")))
    for b in index["blocks"]:
        W, H, D = b["size"]
        atlas = np.asarray(Image.open(os.path.join(ROOT, "pages", "assets", "cut", b["color"])).convert("RGB"))
        cols = 16
        rows = -(-D // cols)
        out = np.zeros((rows * H, cols * W, 3), np.uint8)
        for k in range(D):
            sy, sx = (k // b["cols"]) * H, (k % b["cols"]) * W
            dy, dx = (k // cols) * H, (k % cols) * W
            out[dy:dy + H, dx:dx + W] = atlas[sy:sy + H, sx:sx + W]
        Image.fromarray(out).save(os.path.join(a.out, "volumes", f"{b['name']}_volume.png"))
        report["volume_" + b["name"]] = {"tile": [W, H], "slices": D, "grid": [cols, rows],
                                         "image": [cols * W, rows * H], "from": "the page's JPEG atlas"}

    json.dump(report, open(os.path.join(a.out, "export_report.json"), "w"), indent=1)
    print("wrote", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
