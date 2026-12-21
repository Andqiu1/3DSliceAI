"""Contact sheets: for every texture with a height map, the original and its normals next to the generated texture
and its normals.

    python scripts/contact_sheets.py models/universal_height/model.pt --per-sheet 12 --out runs/contact_sheets

Each row is one texture: original colour | original normals | generated colour | generated normals.  The original
normals are the texture's own normal map (<name>_nor.png) where there is one, and otherwise are computed from its
height map (<name>_disp.png) at the strength its shading suggests (`maps.estimate_strength`).  The generated maps
come from the colour photo alone, as for any new photo: encoded, lattice estimated and colours matched, normals
at the estimated strength (what render_maps.py draws without --normal).  Held-out textures (never trained on) are
marked.  Each tile shows a --crop px square at full scale, shrunk to --tile px.
"""
import argparse, glob, json, os, sys, time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from texsynth import checkpoint
from texsynth.color import color_transform
from texsynth.device import pick_device, use_exact_gpu_math
from texsynth.maps import estimate_strength, exemplar_height, generate_maps, load_height, texture_strength
from texsynth.normals import encode_normals, normals_from_height
from texsynth.pitch import lattice_params


def font(size):
    for f in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="+", help="one model, or several to compare side by side")
    ap.add_argument("--names", default="", help="these textures only (comma-separated), in this order")
    ap.add_argument("--prefix", default="contact_sheet")
    ap.add_argument("--data", default="assets/polyhaven")
    ap.add_argument("--per-sheet", type=int, default=12)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--x", type=int, default=1_000_000, help="where the generated crop is taken")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/contact_sheets")
    a = ap.parse_args()
    dev = pick_device(a.device); use_exact_gpu_math()
    models = [checkpoint.load(c, dev) + (checkpoint.load_encoder(c, dev), os.path.basename(os.path.dirname(os.path.abspath(c))))
              for c in a.ckpt]
    hold_path = os.path.join(os.path.dirname(a.ckpt[0]), "holdout.json")
    held = set(json.load(open(hold_path))["holdout"]) if os.path.exists(hold_path) else set()
    names = [os.path.basename(p)[:-9] for p in sorted(glob.glob(os.path.join(a.data, "*_disp.png")))
             if os.path.exists(p[:-9] + "_diff.png")]
    if a.names:
        names = [n for n in a.names.split(",") if n in names]
    os.makedirs(a.out, exist_ok=True)
    C, T, LBL, HEAD = a.crop, a.tile, 24, 34
    f_lbl, f_head = font(15), font(18)
    shrink = lambda im: np.asarray(Image.fromarray(im).resize((T, T), Image.LANCZOS))
    n_sheets = (len(names) + a.per_sheet - 1) // a.per_sheet
    t0 = time.time()
    for s in range(n_sheets):
        chunk = names[s * a.per_sheet:(s + 1) * a.per_sheet]
        ncol = 2 + 2 * len(models)
        sheet = Image.new("RGB", (ncol * T, HEAD + len(chunk) * (T + LBL)), (18, 18, 18))
        d = ImageDraw.Draw(sheet)
        heads = ["original", "original normals"] + sum(([f"generated ({m[4]})", f"normals ({m[4]})"] if len(models) > 1
                                                       else ["generated", "generated normals"] for m in models), [])
        for i, h in enumerate(heads):
            d.text((i * T + 6, 8), h, fill=(230, 230, 230), font=f_head)
        for r, n in enumerate(chunk):
            ex = np.asarray(Image.open(os.path.join(a.data, f"{n}_diff.png")).convert("RGB"))
            nor_path = os.path.join(a.data, f"{n}_nor.png")
            if os.path.exists(nor_path):
                ex_nm, src = np.asarray(Image.open(nor_path).convert("RGB")), "real normal map"
                ex_nm = np.asarray(Image.fromarray(ex_nm).resize(ex.shape[1::-1], Image.LANCZOS))
            else:
                eh = exemplar_height(load_height(os.path.join(a.data, f"{n}_disp.png"))).numpy()
                if eh.shape != ex.shape[:2]:
                    eh = np.asarray(Image.fromarray(eh.astype(np.float32), mode="F").resize(ex.shape[1::-1], Image.BILINEAR))
                st = estimate_strength(ex, eh)
                nm = encode_normals(normals_from_height(torch.from_numpy(eh.astype(np.float64)), st))
                ex_nm = np.pad((nm.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8), ((1, 1), (1, 1), (0, 0)), mode="edge")
                src = f"normals from height map (strength {st:.1f})"
            y = HEAD + r * (T + LBL)
            tiles = [ex[:C, :C], ex_nm[:C, :C]]
            lp = None
            for model, _, seed, enc, label in models:
                with torch.no_grad():
                    code = enc.encode(torch.from_numpy(ex.copy()).permute(2, 0, 1).float() / 255.0).to(dev)
                    if model.cfg.plattice and lp is None:
                        lp = lattice_params(ex.astype(np.float64) / 255.0)
                    ct = color_transform(model, seed, ex, code=code, lattice_params=lp, device=dev)
                    gs = texture_strength(model, seed, ex, device=dev, code=code, lattice_params=lp, color=ct)
                    m = generate_maps(model, seed, a.x, 0, C, C, device=dev, code=code, lattice_params=lp, color=ct,
                                      normal_strength=gs)
                tiles += [m["diffuse"], m["normal"]]
            for i, im in enumerate(tiles):
                sheet.paste(Image.fromarray(shrink(np.ascontiguousarray(im))), (i * T, y))
            tag = "  [held out]" if n in held else ""
            d.text((6, y + T + 4), f"{n}{tag}  |  {src}", fill=(255, 210, 120) if tag else (220, 220, 220), font=f_lbl)
            d.text((2 * T + 6, y + T + 4), "generated from the photo alone" + (f", strength {gs:.1f}" if len(models) == 1 else ""),
                   fill=(170, 200, 255), font=f_lbl)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        path = os.path.join(a.out, f"{a.prefix}_{s + 1:02d}.jpg")
        sheet.save(path, quality=90)
        print(f"wrote {path} ({len(chunk)} textures, {time.time() - t0:.0f}s so far)", flush=True)


if __name__ == "__main__":
    main()
