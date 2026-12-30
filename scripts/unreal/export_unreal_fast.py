"""Give an Unreal project the fast versions of the networks.

    python scripts/unreal/export_unreal_fast.py --project C:/Users/me/UnrealProjects/MyProject \\
        [--fracture models/fracture_net/model.pt] [--preview runs/fracture_fast/preview/model.pt] [--threads 6]

It writes, into the project's SliceData (made by scripts/unreal/export_unreal_sim.py):

  cracks/cracks.onnx            the crack network, so ONNX Runtime runs it instead of the plugin's own loops.
                                Its weights are rounded to half precision first, as model.bin stores them.
  fracture/fracture.onnx        the fracture network in 8 bits (ONNX Runtime's static quantization, calibrated
  fracture/model.json           on slabs of stone, half of them read from a block's toughness as the plugin reads
                                them; the last layer stays in 32 bits), and its settings with --polish steps of
                                polish (20 by default; the previews get none).
  fracture_preview/...          the same for a preview network from scripts/train/train_fracture_fast.py, if given.
  fracture_preview4/...         a second preview network for breaks at a quarter of the resolution (big faces), if
                                given; the first then does those at half.

and sets the number of threads ONNX Runtime uses in the editor and in a game (Config/DefaultEngine.ini).  On a
laptop with 4 fast and 8 slow cores 6 threads was quickest; the engine's defaults are every core in the
editor and 1 thread in a game.  Each network is checked against PyTorch and the time of one run is printed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts", "train")]
from texsynth.cracks import Cracks
from texsynth.data import load_color
from texsynth.fracnet import Fracture
from texsynth.toughness import block_toughness, slab_from_block, stone_toughness
from train_fracture_fast import BLOCK, block_frame, crack_lift

SECTION = "[/Script/NNERuntimeORT.NNERuntimeORTSettings]"


def session(path, threads):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


def seconds(sess, x, reps=5):
    feed = {sess.get_inputs()[0].name: x}
    sess.run(None, feed)
    best = []
    for _ in range(reps):
        start = time.perf_counter()
        sess.run(None, feed)
        best.append(time.perf_counter() - start)
    return float(np.median(best))


def export_cracks(project, threads):
    cr = Cracks.load(os.path.join(ROOT, "models", "crack_net", "model.pt"))
    net = cr.net.eval()
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(p.half().float())
    x = torch.randn(1, 6, 64, 128)
    path = os.path.join(project, "SliceData", "cracks", "cracks.onnx")
    torch.onnx.export(net, x, path, opset_version=17, dynamo=False, input_names=["features"], output_names=["logits"])
    with torch.no_grad():
        want = net(x).numpy()
    s = session(path, threads)
    got = s.run(None, {"features": x.numpy()})[0]
    print(f"cracks.onnx: largest difference from PyTorch {float(np.abs(got - want).max()):.1e}, "
          f"{1000 * seconds(s, x.numpy()):.1f} ms a blow")


def slabs(fr, n, size, step, rng, grid_share=0.75, how="sample"):
    """Log toughness of n random slabs (n, D, size, size): at a step above 1 the middle of every step x step block, or
    with how="mean" its mean.  A share of grid_share of them are read from a block's toughness, as the plugin reads
    them; the others are hashed."""
    out, block = [], None
    colors = {m: load_color(m) for m in list(fr.meta["luminance"])[:n]}   # each photo once, not once a slab
    for k in range(n):
        material = list(fr.meta["luminance"])[k % len(fr.meta["luminance"])]
        color = colors[material]
        side = size * step
        x0, y0 = (int(c) for c in rng.integers(0, color.shape[1] - side, 2))
        crop = color[:, y0:y0 + side, x0:x0 + side]
        spots = [(float(rng.uniform(0, side)), float(rng.uniform(0, side)), float(rng.uniform(0.3, 2.4)))
                 for _ in range(int(rng.integers(0, 3)))]
        if k < round(n * grid_share):
            if block is None:
                block = block_toughness(int(rng.integers(0, 1 << 31)), BLOCK, fr.meta.get("disorder", 0.6))
            at, u, v, nrm = block_frame(side, rng)
            slab = slab_from_block(block[0], block[1], crop, fr.meta["luminance"][material], at, u, v, nrm, fr.depth,
                                   crack_lift(side, rng), spots)
        else:
            u0, v0 = (int(c) for c in rng.integers(-(1 << 20), 1 << 20, 2))
            slab = stone_toughness(crop, int(rng.integers(0, 1 << 31)), u0, v0, fr.depth, fr.meta["luminance"][material],
                                   fr.meta.get("disorder", 0.6), [(u0 + a, v0 + b, e) for a, b, e in spots])
        log = slab.log()
        log = torch.nn.functional.avg_pool2d(log, step) if how == "mean" else log[:, step // 2::step, step // 2::step]
        out.append(log.numpy().astype(np.float32))
    return np.stack(out)


def export_fracture(ckpt, folder, threads, step, polish, scratch):
    import onnx
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    fr = Fracture.load(ckpt)
    fr.net.eval()
    os.makedirs(folder, exist_ok=True)
    plain = os.path.join(scratch, "plain.onnx")
    ready = os.path.join(scratch, "ready.onnx")
    path = os.path.join(folder, "fracture.onnx")
    torch.onnx.export(fr.net, torch.randn(1, fr.depth, 64, 96), plain, opset_version=17, dynamo=False,
                      input_names=["log_toughness"], output_names=["height"],
                      dynamic_axes={"log_toughness": {2: "H", 3: "W"}, "height": {1: "H", 2: "W"}})
    rng = np.random.default_rng(5)
    how = fr.meta.get("preview", {}).get("input", "sample") if step > 1 else "sample"
    calibration = slabs(fr, 16, {1: 128, 2: 96, 4: 80}[step], step, rng, grid_share=0.5, how=how)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter({"log_toughness": c[None]} for c in calibration)

        def get_next(self):
            return next(self.it, None)

    quant_pre_process(plain, ready, skip_symbolic_shape=True)
    # Ranges from the 99.999th percentile, not the extremes, and the last layer (one channel, the height) left in
    # 32 bits: on 128 slabs read from blocks the 8-bit breaks then come within 0.02 voxel of the 32-bit ones.
    last = [n.name for n in onnx.load(ready).graph.node if n.op_type == "Conv"][-1:]
    quantize_static(ready, path, Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.Percentile, nodes_to_exclude=last)
    test = slabs(fr, 4, 340 // step // 4 * 4, step, np.random.default_rng(11), grid_share=0.5, how=how)
    with torch.no_grad():
        want = fr.net(torch.from_numpy(test)).numpy()
    s8, s32 = session(path, threads), session(plain, threads)
    got = np.concatenate([s8.run(None, {"log_toughness": t[None]})[0] for t in test])
    print(f"{os.path.relpath(path, os.path.dirname(os.path.dirname(folder)))}: 8 bits differ from PyTorch by "
          f"{float(np.abs(got - want).mean()):.2f} voxels on average; {test.shape[2]}x{test.shape[3]} in "
          f"{1000 * seconds(s8, test[:1]):.0f} ms (32 bits {1000 * seconds(s32, test[:1]):.0f} ms)")

    with open(os.path.join(ROOT, "pages", "assets", "fracture", "model.json"), encoding="utf-8") as fh:
        settings = json.load(fh)
    for key in ("ops", "biasAt", "heldOut", "steps"):   # the browser's weights and notes, not this network's
        settings.pop(key, None)
    settings.update({"depth": fr.depth, "params": fr.net.n_params(), "widths": list(fr.net.widths),
                     "dilations": list(fr.net.dilations), "polish": polish,
                     "checkpoint": os.path.relpath(os.path.abspath(ckpt), ROOT).replace("\\", "/")})
    if step > 1:
        settings["preview"] = fr.meta.get("preview", {"steps": [2, 4]})
    with open(os.path.join(folder, "model.json"), "w", encoding="utf-8") as fh:
        json.dump(settings, fh)


def set_threads(project, threads):
    ini = os.path.join(project, "Config", "DefaultEngine.ini")
    text = open(ini, encoding="utf-8").read() if os.path.exists(ini) else ""
    lines = (f"{SECTION}\n"
             f"EditorThreadingOptions=(bUseGlobalThreadPool=True,IntraOpNumThreads={threads},InterOpNumThreads=0,ExecutionMode=SEQUENTIAL)\n"
             f"GameThreadingOptions=(bUseGlobalThreadPool=True,IntraOpNumThreads={threads},InterOpNumThreads=1,ExecutionMode=SEQUENTIAL)\n")
    pattern = re.compile(re.escape(SECTION) + r"\n(?:[^\[\n][^\n]*\n?)*")
    text = pattern.sub(lines, text) if SECTION in text else text.rstrip("\n") + "\n\n" + lines
    with open(ini, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(f"{ini}: ONNX Runtime uses {threads} threads in the editor and in a game")


def main():
    ap = argparse.ArgumentParser(description="Give an Unreal project the fast versions of the networks.")
    ap.add_argument("--project", required=True, help="the folder of the .uproject")
    ap.add_argument("--fracture", default=os.path.join(ROOT, "models", "fracture_net", "model.pt"))
    ap.add_argument("--polish", type=int, default=20, help="polish steps after the fracture network")
    ap.add_argument("--preview", help="model.pt of a preview network (scripts/train/train_fracture_fast.py)")
    ap.add_argument("--preview4", help="model.pt of a preview network for quarter resolution only (big faces)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--scratch", default=None, help="a folder for files on the way (default: a new temporary one)")
    a = ap.parse_args()
    if a.preview and not a.preview4:
        trained = torch.load(a.preview, map_location="cpu", weights_only=False).get("preview", {}).get("steps", [2, 4])
        if 4 not in trained:
            sys.exit(f"{a.preview} was trained for 1/{trained} only: Unreal would use it at 1/4 too, so give --preview4 as well")
    data = os.path.join(a.project, "SliceData")
    if not os.path.isdir(os.path.join(data, "cracks")):
        sys.exit(f"no SliceData in {a.project}: run scripts/unreal/export_unreal_sim.py first")
    a.scratch = a.scratch or tempfile.mkdtemp(prefix="slice_onnx_")
    os.makedirs(a.scratch, exist_ok=True)
    export_cracks(a.project, a.threads)
    export_fracture(a.fracture, os.path.join(data, "fracture"), a.threads, 1, a.polish, a.scratch)
    if a.preview:
        export_fracture(a.preview, os.path.join(data, "fracture_preview"), a.threads, 2 if a.preview4 else 4, 0, a.scratch)
    quarter = os.path.join(data, "fracture_preview4")
    if a.preview4:
        export_fracture(a.preview4, quarter, a.threads, 4, 0, a.scratch)
    elif os.path.isdir(quarter):   # an older one would still be used
        shutil.rmtree(quarter)
        print(f"removed {quarter}: no --preview4 this time")
    set_threads(a.project, a.threads)


if __name__ == "__main__":
    main()
