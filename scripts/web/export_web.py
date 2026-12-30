"""Export a trained shared model for the in-browser demo (pages/assets/universal.js).

    python scripts/web/export_web.py runs/shared/model.pt --out pages/assets/model --note "step 2000"
    python scripts/web/export_web.py runs/shared/model.pt --out pages/assets/model --gallery pages/assets/img/universal_gallery.jpg

Writes model.json (architecture, texture names, tensor offsets) and model.bin (float16 weights, packed
four channels per texel in the order the WebGL shaders read them).  Needs the shared-model code
(`texsynth.checkpoint`, texture-conditioned `Generator`).  Pass --src to use another source tree.

A model with height (models/universal_height) also gets, per texture, the constants the page needs to draw it:
the parametric lattice, the colour correction and the normal steepness.  Name the textures to ship with
--textures, and give a photo for one with --photo name=path (it is encoded if the checkpoint does not have it):

    python scripts/web/export_web.py models/universal_height/model.pt --out pages/assets/model_height \
        --textures brick_wall_006,trail,marble --photo trail=assets/materials/trail_diff.png --photo marble=assets/materials/marble_diff.png

A texture without a photo gets a thumbnail of its own output (thumb_<name>.jpg) and no colour correction.
"""
import argparse, json, os, sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")


def pack_conv(w, k):
    """w: (cout, cin, k, k) -> float array [ol][tap][il][j][i4] with channels padded to multiples of 4."""
    cout, cin = w.shape[:2]
    co, ci = -(-cout // 4) * 4, -(-cin // 4) * 4
    p = np.zeros((co, ci, k, k), np.float32)
    p[:cout, :cin] = w
    p = p.reshape(co // 4, 4, ci // 4, 4, k * k)        # ol, j, il, i4, tap
    return np.ascontiguousarray(p.transpose(0, 4, 2, 1, 3)).reshape(-1)


def height_textures(model, seed, ckpt, codes, names, photos, out):
    """Per-texture constants of a model with height, as `scripts/render/render_maps.py` computes them.  Adds to `codes`
    the code of any texture that is only known by its photo.  Returns them and every texture's lattice, as measured."""
    import numpy as np
    import torch
    from PIL import Image
    from texsynth import checkpoint
    from texsynth.color import color_transform
    from texsynth.maps import generate_maps, texture_strength
    from texsynth.noise import canon_params
    from texsynth.pitch import lattice_params

    stored = checkpoint.load_lattice_params(ckpt)
    os.makedirs(out, exist_ok=True)
    enc, textures = None, []
    for n in names:
        ex = np.asarray(Image.open(photos[n]).convert("RGB")) if n in photos else None
        lp = stored.get(n)
        if n not in codes:
            if ex is None:
                raise SystemExit(f"{n}: not in the checkpoint, give its photo with --photo {n}=path")
            enc = enc or checkpoint.load_encoder(ckpt)
            with torch.no_grad():
                codes[n] = enc.encode(torch.from_numpy(ex.copy()).permute(2, 0, 1).float() / 255.0)
        if lp is None:
            if ex is None:
                raise SystemExit(f"{n}: no stored lattice, give its photo")
            lp = stored[n] = lattice_params(ex.astype(np.float64) / 255.0)
        if len(lp) > 6 and any(lp[6:8]):
            raise SystemExit(f"{n}: only plain grids can be exported, not the layout {list(lp[6:8])}")
        color = None if ex is None else color_transform(model, seed, ex, code=codes[n], lattice_params=lp)
        strength = texture_strength(model, seed, ex, code=codes[n], lattice_params=lp, color=color)
        Px, Py, num, den, vert, sx, sy = canon_params(lp)
        t = {"lattice": [Px, Py, num, den, vert, sx, sy], "strength": strength, "photo": ex is not None}
        if color is not None:
            t["colorA"], t["colorB"] = color[0].tolist(), color[1].tolist()
        textures.append(t)
        if ex is None:
            m = generate_maps(model, seed, 1_000_000, 0, 160, 160, code=codes[n], lattice_params=lp, normal_strength=strength)
            Image.fromarray(m["diffuse"]).save(os.path.join(out, f"thumb_{n}.jpg"), quality=85)
        print(f"  {n}: lattice {t['lattice']}, normal strength {strength:.2f}", flush=True)
    return textures, stored


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", required=True, help="output folder for model.json and model.bin")
    ap.add_argument("--src", default=os.path.join(ROOT, "src"))
    ap.add_argument("--note", default="", help="free text shown on the page, e.g. 'snapshot at step 2000'")
    ap.add_argument("--coarse-interp", choices=["auto", "block", "smooth"], default="auto",
                    help="how coarse noise lattices are read (auto: from the noise module)")
    ap.add_argument("--gallery", default=None, help="also write a generated-vs-exemplar JPEG here")
    ap.add_argument("--textures", default=None, help="comma-separated textures to ship (default: all)")
    ap.add_argument("--photo", action="append", default=[], help="name=path of a texture's colour photo (height models)")
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import inspect, torch
    from texsynth import checkpoint, noise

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
    photos = dict(p.split("=", 1) for p in a.photo)
    names = a.textures.split(",") if a.textures else list(codes)
    textures, lattices = None, checkpoint.load_lattice_params(a.ckpt)      # a model with a parametric lattice needs its texture's
    if cfg.out_ch == 4:
        textures, lattices = height_textures(model, seed, a.ckpt, codes, names, photos, a.out)
    code_off = add(np.stack([codes[n].detach().cpu().numpy() for n in names]))

    os.makedirs(a.out, exist_ok=True)
    np.concatenate(chunks).tofile(os.path.join(a.out, "model.bin"))
    extra = {}
    if textures is not None:
        extra = {"plattice": bool(cfg.plattice), "platticeStages": bool(cfg.plattice_stages),
                 "noiseStages": cfg.noise_stages, "inject": sorted(model.inject), "textures": textures}
    manifest = {"seed": int(seed), "noiseCh": cfg.noise_ch, "coarse": [list(c) for c in cfg.coarse],
                "coarseInterp": interp, "embedDim": cfg.embed_dim, "stride": cfg.stride,
                "receptiveField": model.receptive_field(), "params": model.n_params(), "ops": ops, "out": out,
                "names": names, "codes": code_off, "note": a.note, "format": "fp16", **extra}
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
            g = generate_region(model, seed, 1_000_000, 0, S, S, code=codes[n], lattice_params=lattices.get(n))
            sheet.paste(Image.fromarray(g[..., :3]), (S * i, 0))
            try:
                ex = (load_exemplar(map_path(n, "diff"))[:, :S, :S].permute(1, 2, 0) * 255).round().byte().numpy()
                sheet.paste(Image.fromarray(ex), (S * i, S))
            except FileNotFoundError:
                pass
        sheet.save(a.gallery, quality=88)
        print("wrote", a.gallery)


if __name__ == "__main__":
    main()
