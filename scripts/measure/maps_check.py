"""How good are the generated height and normals?  For textures the model never trained on (or --names), each
encoded from its colour photo only:

    python scripts/measure/maps_check.py runs/proto_J/model.pt --unseen --show castle_brick_broken_06,rock_wall_10

  height VGG/floor   VGG distance of the generated height to the exemplar's height, over the floor (two crops of the
                     exemplar's own height), as for colour.  Also for a baseline that uses the generated colour's
                     luminance as height (the usual trick when no height map exists): if the model is no better than
                     that, it has learned nothing about relief.
  colour-height r    correlation of luminance and height, exemplar vs generated (are the high parts the bright ones,
                     the dark ones, or neither, as in the exemplar?).
  tilt               for textures with a real normal map (<name>_nor.png): mean angle from straight up of the real
                     normals and of the normals computed from the generated height (strength fitted on the exemplar).
Writes <ckpt dir>/maps_check.png: per texture, exemplar colour | height | lit, then generated colour | height | lit.
"""
import argparse, glob, json, os, sys
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from texsynth import checkpoint
from texsynth.color import color_transform
from texsynth.flow import flow_params_for
from texsynth.data import stretch_to_unit
from texsynth.device import pick_device, use_exact_gpu_math
from texsynth.loss import VGGSlicedLoss
from texsynth.maps import DEFAULT_STRENGTH, fit_strength, generate_maps, lit, load_height, texture_strength
from texsynth.normals import encode_normals, normals_from_height
from texsynth.pitch import lattice_params


def lum(rgb):
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def tilt(nm_u8):
    """Mean angle (degrees) of an OpenGL normal map's normals from straight up."""
    z = nm_u8[..., 2].astype(np.float64) / 255 * 2 - 1
    return float(np.degrees(np.arccos(np.clip(z, -1, 1))).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--data", default="assets/polyhaven")
    ap.add_argument("--unseen", action="store_true", help="every texture of --data with a height map the model did not train on")
    ap.add_argument("--names", default="", help="these textures instead (comma-separated)")
    ap.add_argument("--show", default="", help="textures for the montage (default: the first 8 checked)")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = pick_device(a.device); use_exact_gpu_math()
    vgg = VGGSlicedLoss().to(dev)
    model, _, seed = checkpoint.load(a.ckpt, dev)
    enc = checkpoint.load_encoder(a.ckpt, dev); enc.attach(vgg)
    info = json.load(open(os.path.join(os.path.dirname(a.ckpt), "holdout.json")))
    if a.names:
        names = a.names.split(",")
    elif a.unseen:
        names = [os.path.basename(p)[:-9] for p in sorted(glob.glob(os.path.join(a.data, "*_diff.png")))
                 if os.path.basename(p)[:-9] not in set(info["train"])]
    else:
        names = info["holdout"]
    names = [n for n in names if os.path.exists(os.path.join(a.data, f"{n}_disp.png"))]
    show = a.show.split(",") if a.show else names[:8]
    S, T = a.size, 256

    def v3(hmap):                       # (H, W) float -> (1, 3, H, W) on the device
        return torch.as_tensor(hmap, dtype=torch.float32).to(dev)[None, None].expand(1, 3, -1, -1)

    rows, tiles, stored_flow = [], [], checkpoint.load_flow_params(a.ckpt)
    for n in names:
        ex = np.asarray(Image.open(os.path.join(a.data, f"{n}_diff.png")).convert("RGB"))
        eh = stretch_to_unit(torch.from_numpy(load_height(os.path.join(a.data, f"{n}_disp.png"))))[0].numpy()
        nor_path = os.path.join(a.data, f"{n}_nor.png")
        real_nm = np.asarray(Image.open(nor_path).convert("RGB")) if os.path.exists(nor_path) else None
        strength = fit_strength(eh, real_nm) if real_nm is not None else DEFAULT_STRENGTH
        with torch.no_grad():
            code = enc.encode(torch.from_numpy(ex.copy()).permute(2, 0, 1).float() / 255.0).to(dev)
            lp = lattice_params(ex.astype(np.float64) / 255.0) if model.cfg.plattice else None
            fp = flow_params_for(model, stored_flow, n, ex / 255.0)
            ct = color_transform(model, seed, ex, code=code, lattice_params=lp, device=dev, flow_params=fp)
            est = texture_strength(model, seed, ex, device=dev, code=code, lattice_params=lp, color=ct, flow_params=fp)
            strength = strength if real_nm is not None else est
            m = generate_maps(model, seed, 0, 0, S, S, device=dev, code=code, lattice_params=lp, color=ct,
                              normal_strength=strength, flow_params=fp)
            gh = m["height"].astype(np.float64) / 65535.0
            base = stretch_to_unit(torch.from_numpy(lum(m["diffuse"].astype(np.float32) / 255)))[0].numpy()
            ra, rb = v3(eh[:S, :S]), v3(np.roll(eh, (300, 300), (0, 1))[:S, :S])
            floor = max(vgg(rb, ra).item(), 1e-9)
            r_model, r_base = vgg(v3(gh), ra).item() / floor, vgg(v3(base), ra).item() / floor
        r_ex = float(np.corrcoef(lum(ex.astype(np.float64)).ravel(), eh.ravel())[0, 1])
        r_gen = float(np.corrcoef(lum(m["diffuse"].astype(np.float64)).ravel(), gh.ravel())[0, 1])
        row = {"name": n, "height_vgg_floor": r_model, "lum_baseline_vgg_floor": r_base, "r_exemplar": r_ex,
               "r_generated": r_gen, "strength": strength, "estimated_strength": est}
        if real_nm is not None:
            row["tilt_real"], row["tilt_generated"] = tilt(real_nm), tilt(m["normal"])
            est_nm = (encode_normals(normals_from_height(torch.from_numpy(gh), est)).permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)
            row["tilt_estimated"] = tilt(est_nm)            # what render_maps.py draws: the estimated strength
        rows.append(row)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()          # shapes vary per texture: without this the cache grows to tens of GB
        print(f"{n:34s} height VGG/floor {r_model:6.1f} (luminance baseline {r_base:6.1f})   colour-height r "
              f"exemplar {r_ex:+.2f} generated {r_gen:+.2f}"
              + (f"   tilt real {row['tilt_real']:4.1f} gen {row['tilt_generated']:4.1f} deg (strength {strength:.1f}), "
                 f"with the estimated strength {est:.1f}: {row['tilt_estimated']:4.1f} deg"
                 if real_nm is not None else ""), flush=True)
        if n in show:
            ex_nm = real_nm if real_nm is not None else (encode_normals(normals_from_height(
                torch.from_numpy(eh.astype(np.float64)), strength)).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            ex_nm = ex_nm if ex_nm.shape[:2] == ex.shape[:2] else np.pad(ex_nm, ((1, 1), (1, 1), (0, 0)), mode="edge")
            g8 = lambda hm: np.repeat((np.clip(hm, 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=2)
            L = (-1, 1, 0.8)
            tiles.append(np.concatenate([ex[:T, :T], g8(eh[:T, :T]), lit(ex[:T, :T], ex_nm[:T, :T], L),
                                         m["diffuse"][:T, :T], g8(gh[:T, :T]), lit(m["diffuse"][:T, :T], m["normal"][:T, :T], L)], axis=1))
    med = lambda k: float(np.median([r[k] for r in rows if k in r]))
    agree = float(np.mean([abs(r["r_generated"] - r["r_exemplar"]) for r in rows]))
    sign = sum(1 for r in rows if abs(r["r_exemplar"]) > 0.2 and np.sign(r["r_generated"]) == np.sign(r["r_exemplar"]))
    strong = sum(1 for r in rows if abs(r["r_exemplar"]) > 0.2)
    print(f"\n{len(rows)} textures: height VGG/floor median {med('height_vgg_floor'):.1f} (luminance baseline "
          f"{med('lum_baseline_vgg_floor'):.1f}, model better on {sum(r['height_vgg_floor'] < r['lum_baseline_vgg_floor'] for r in rows)}); "
          f"colour-height r off by {agree:.2f} on average, right sign on {sign}/{strong} textures where |r| > 0.2")
    tl = [r for r in rows if "tilt_real" in r]
    if tl:
        print(f"tilt (deg), {len(tl)} with real normal maps: real median {med('tilt_real'):.1f}, generated median "
              f"{med('tilt_generated'):.1f}, mean abs diff {np.mean([abs(r['tilt_real'] - r['tilt_generated']) for r in tl]):.1f}; "
              f"with the estimated strength (what render_maps.py draws): median {med('tilt_estimated'):.1f}, mean abs diff "
              f"{np.mean([abs(r['tilt_real'] - r['tilt_estimated']) for r in tl]):.1f}")
    out = os.path.dirname(a.ckpt)
    json.dump(rows, open(os.path.join(out, "maps_check.json"), "w"), indent=1)
    if tiles:
        Image.fromarray(np.concatenate(tiles, axis=0)).save(os.path.join(out, "maps_check.png"))
        print("wrote", os.path.join(out, "maps_check.png"))


if __name__ == "__main__":
    main()
