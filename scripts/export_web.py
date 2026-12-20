"""Export a trained shared model for the in-browser demo (pages/universal.js).

    python scripts/export_web.py runs/shared/model.pt --out pages/assets/model --note "step 2000"
    python scripts/export_web.py runs/shared/model.pt --out pages/assets/model --gallery pages/assets/img/universal_gallery.jpg

Writes model.json (architecture, texture names, tensor offsets) and model.bin (float16 weights, packed
four channels per texel in the order the WebGL shaders read them).  Needs the shared-model code
(`texsynth.checkpoint`, texture-conditioned `Generator`).  Pass --src to use another source tree.
"""
import argparse, json, os, sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def pack_conv(w, k):
    """w: (cout, cin, k, k) -> float array [ol][tap][il][j][i4] with channels padded to multiples of 4."""
    cout, cin = w.shape[:2]
    co, ci = -(-cout // 4) * 4, -(-cin // 4) * 4
    p = np.zeros((co, ci, k, k), np.float32)
    p[:cout, :cin] = w
    p = p.reshape(co // 4, 4, ci // 4, 4, k * k)        # ol, j, il, i4, tap
    return np.ascontiguousarray(p.transpose(0, 4, 2, 1, 3)).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", required=True, help="output folder for model.json and model.bin")
    ap.add_argument("--src", default=os.path.join(ROOT, "src"))
    ap.add_argument("--note", default="", help="free text shown on the page, e.g. 'snapshot at step 2000'")
    ap.add_argument("--coarse-interp", choices=["auto", "block", "smooth"], default="auto",
                    help="how coarse noise lattices are read (auto: from the noise module)")
    ap.add_argument("--gallery", default=None, help="also write a generated-vs-exemplar JPEG here")
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import inspect, torch
    from texsynth import checkpoint, noise
    from texsynth.model import Generator

    model, codes, seed = checkpoint.load(a.ckpt)
    cfg = model.cfg
    interp = a.coarse_interp
    if interp == "auto":
        interp = "smooth" if "smoothstep" in inspect.getsource(noise.build_input) else "block"

    chunks, off = [], 0

    def add(arr):
        nonlocal off
        arr = np.asarray(arr, np.float32).reshape(-1)
        chunks.append(arr.astype(np.float16))
        o = off
        off += arr.size
        return {"off": o, "n": int(arr.size)}

    ops, k = [], 0
    for m in model.body:
        name = type(m).__name__
        if name == "Conv2d":
            f = model.film[k]
            ops.append({"t": "conv", "cin": m.in_channels, "cout": m.out_channels, "dil": m.dilation[0],
                        "w": add(pack_conv(m.weight.detach().numpy(), 3)), "b": add(m.bias.detach().numpy()),
                        "fw": add(f.weight.detach().numpy()), "fb": add(f.bias.detach().numpy())})
            k += 1
        elif name == "Upsample":
            ops.append({"t": "up"})
        elif name == "Binomial":
            ops.append({"t": "binomial"})
        else:
            raise SystemExit(f"unsupported layer {name}")
    out = {"cin": model.out.in_channels, "cout": model.out.out_channels,
           "w": add(pack_conv(model.out.weight.detach().numpy(), 1)), "b": add(model.out.bias.detach().numpy())}
    names = list(codes)
    code_off = add(np.stack([codes[n].detach().cpu().numpy() for n in names]))

    os.makedirs(a.out, exist_ok=True)
    np.concatenate(chunks).tofile(os.path.join(a.out, "model.bin"))
    manifest = {"seed": int(seed), "noiseCh": cfg.noise_ch, "coarse": [list(c) for c in cfg.coarse],
                "coarseInterp": interp, "embedDim": cfg.embed_dim, "stride": cfg.stride,
                "receptiveField": model.receptive_field(), "params": model.n_params(), "ops": ops, "out": out,
                "names": names, "codes": code_off, "note": a.note, "format": "fp16"}
    with open(os.path.join(a.out, "model.json"), "w") as fh:
        json.dump(manifest, fh, separators=(",", ":"))
    print(f"wrote {a.out}/model.bin ({off * 2 / 1e6:.2f} MB) and model.json: {len(names)} textures {names}, "
          f"rf {model.receptive_field()} px, coarse noise '{interp}'")

    if a.gallery:
        from PIL import Image
        from texsynth.data import load_exemplar, map_path
        from texsynth.region import generate_region
        S = 256
        sheet = Image.new("RGB", (S * len(names), S * 2))
        for i, n in enumerate(names):
            g = generate_region(model, seed, 1_000_000, 0, S, S, code=codes[n])
            sheet.paste(Image.fromarray(g), (S * i, 0))
            try:
                ex = (load_exemplar(map_path(n, "diff"))[:, :S, :S].permute(1, 2, 0) * 255).round().byte().numpy()
                sheet.paste(Image.fromarray(ex), (S * i, S))
            except FileNotFoundError:
                pass
        sheet.save(a.gallery, quality=88)
        print("wrote", a.gallery)


if __name__ == "__main__":
    main()
