"""Download a varied set of CC0 diffuse maps from Poly Haven (https://polyhaven.com) as training textures.

    python -I scripts/train/fetch_polyhaven.py --out assets/polyhaven --count 150

Picks the textures evenly across Poly Haven's material groups (stone, brick, ground, wood, ...), seeded so the
same set is chosen every time, skips non-square ones, downloads each 1k diffuse PNG, checks its size and MD5
against what the API lists, and decodes it as a last check.  Writes <id>_diff.png and manifest.json (name, author,
categories, source URL, licence).  All Poly Haven assets are CC0.  The images are not meant to be committed to
git (about 2 MB each): run this script to get them.  Downloads are resumable: files already there are kept.

    python -I scripts/train/fetch_polyhaven.py --out assets/polyhaven --maps disp            # height of every texture
    python -I scripts/train/fetch_polyhaven.py --out assets/polyhaven --maps nor --ids a,b   # normals of a few
    python -I scripts/train/fetch_polyhaven.py --out assets/polyhaven --add a,b,c             # add chosen textures

With --add, the given ids are downloaded (diffuse) and appended to manifest.json, keeping its entries; then
--maps disp --ids a,b,c fetches their heights.

With --maps, the textures already in manifest.json (or --ids) get more of their maps: disp (16-bit height, written
as <id>_disp.png) or nor (OpenGL normal map, <id>_nor.png), the 1k PNGs, size- and MD5-checked and stored
byte for byte as Poly Haven serves them (no re-encoding, so 16-bit heights keep their precision), except the few that are not
quite square, which are cut to a square and resized to 1024 px (`resized_from` in the manifest gives their size).
"""
import argparse, hashlib, io, json, os, random, sys, time, urllib.request

from PIL import Image

API = "https://api.polyhaven.com"
UA = "texture-research-client"
Image.MAX_IMAGE_PIXELS = 4096 * 4096          # the files are 1k; refuse anything surprising

# Share of the set per Poly Haven group (before scaling to --count), roughly proportional but flattened,
# so the small groups (metal, textiles, ceramic) are not drowned out by stone and brick.
SHARE = {"Stone": 22, "Brick & Block": 18, "Ground & Terrain": 24, "Wood": 24, "Concrete": 16,
         "Textiles & Leather": 14, "Ceramic": 8, "Metal": 8, "Asphalt & Bitumen": 7,
         "Plastic & Rubber": 4, "Organic": 4, "Paper & Card": 1}


def get(url, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except Exception as e:                           # network hiccup: back off and retry
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def choose(assets, count, seed):
    rng = random.Random(seed)
    groups = {}
    for k, v in sorted(assets.items()):
        if abs(v["dimensions"][0] - v["dimensions"][1]) > 1:      # non-square physical size: skip
            continue
        groups.setdefault(v.get("category", "?").split("/")[0], []).append(k)
    total = sum(SHARE.values())
    picked = []
    for g, ids in sorted(groups.items()):
        n = min(len(ids), max(1, round(count * SHARE.get(g, 2) / total)))
        picked += rng.sample(ids, n)
    rng.shuffle(picked)
    return picked[:count]


MAP_KEYS = {"disp": "Displacement", "nor": "nor_gl"}


def fit_square(im):
    """A near-square 1k image (one side 1024, the other 1000-1048: some fabrics are a few px off) cropped to a
    centred square and resized to 1024 x 1024, a scale change under 2.5%.  16-bit images stay 16-bit.  None if
    the image is not near-square."""
    w, h = im.size
    if 1024 not in (w, h) or not 1000 <= w + h - 1024 <= 1048:
        return None
    m = min(w, h); x0, y0 = (w - m) // 2, (h - m) // 2
    im = im.crop((x0, y0, x0 + m, y0 + m))
    if m == 1024:
        return im
    if im.mode in ("I;16", "I;16B", "I"):
        import numpy as np
        a = np.asarray(im, dtype=np.float32)
        r = np.asarray(Image.fromarray(a).resize((1024, 1024), Image.LANCZOS))
        return Image.fromarray(np.clip(np.round(r), 0, 65535).astype(np.uint16))
    return im.resize((1024, 1024), Image.LANCZOS)


def fetch_maps(out, kind, ids):
    """Download map `kind` (disp or nor) of each texture id into out/<id>_<kind>.png, checked, byte for byte."""
    failed = []
    for n, tid in enumerate(ids, 1):
        dest = os.path.join(out, f"{tid}_{kind}.png")
        try:
            if not os.path.exists(dest):
                f = json.loads(get(f"{API}/files/{tid}"))[MAP_KEYS[kind]]["1k"]["png"]
                data = get(f["url"])
                if len(data) != f["size"] or hashlib.md5(data).hexdigest() != f["md5"]:
                    raise ValueError("size/md5 mismatch")
                im = Image.open(io.BytesIO(data)); im.load()
                if im.size != (1024, 1024):
                    fit = fit_square(im)
                    if fit is None:
                        raise ValueError(f"unexpected size {im.size}")
                    fit.save(dest + ".part.png"); os.replace(dest + ".part.png", dest)
                    print(f"      {tid}_{kind}: {im.size} cropped to a square and resized to 1024", flush=True)
                else:
                    with open(dest + ".part", "wb") as fh:
                        fh.write(data)
                    os.replace(dest + ".part", dest)
                time.sleep(0.2)
            print(f"[{n:3d}/{len(ids)}] {tid}_{kind}", flush=True)
        except Exception as e:
            failed.append((tid, str(e)))
            print(f"[{n:3d}/{len(ids)}] {tid}_{kind}  FAILED: {e}", flush=True)
    print(f"done: {len(ids) - len(failed)} {kind} maps, {len(failed)} failed {failed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/polyhaven")
    ap.add_argument("--count", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--maps", choices=sorted(MAP_KEYS), help="fetch this map of textures already in manifest.json")
    ap.add_argument("--ids", default="", help="with --maps: only these texture ids (comma-separated)")
    ap.add_argument("--add", default="", help="download these texture ids (comma-separated) and add them to manifest.json")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.maps:
        known = [e["id"] for e in json.load(open(os.path.join(a.out, "manifest.json")))]
        ids = [i for i in a.ids.split(",") if i] if a.ids else known
        unknown = [i for i in ids if i not in known]
        if unknown:
            sys.exit(f"not in manifest.json: {unknown}")
        return fetch_maps(a.out, a.maps, ids)
    assets = json.loads(get(f"{API}/assets?t=textures"))
    mpath = os.path.join(a.out, "manifest.json")
    if a.add:
        manifest = json.load(open(mpath)) if os.path.exists(mpath) else []
        known = {e["id"] for e in manifest}
        ids = [i for i in a.add.split(",") if i and i not in known]
        unknown = [i for i in ids if i not in assets]
        if unknown:
            sys.exit(f"not on Poly Haven: {unknown}")
        print(f"adding {len(ids)} textures to the {len(manifest)} in manifest.json", flush=True)
    else:
        ids = choose(assets, a.count, a.seed)
        print(f"{len(assets)} textures listed, taking {len(ids)}", flush=True)
        manifest = []
    failed, resized = [], {}
    if os.path.exists(mpath):                                  # what an earlier run resized stays known
        resized = {e["id"]: e["resized_from"] for e in json.load(open(mpath)) if "resized_from" in e}
    for n, tid in enumerate(ids, 1):
        dest = os.path.join(a.out, f"{tid}_diff.png")
        try:
            f = json.loads(get(f"{API}/files/{tid}"))["Diffuse"]["1k"]["png"]
            if not os.path.exists(dest):
                data = get(f["url"])
                if len(data) != f["size"] or hashlib.md5(data).hexdigest() != f["md5"]:
                    raise ValueError("size/md5 mismatch")
                im = Image.open(io.BytesIO(data)); im.load()
                if im.size != (1024, 1024):
                    fit = fit_square(im)
                    if fit is None:
                        raise ValueError(f"unexpected size {im.size}")
                    resized[tid] = list(im.size); im = fit
                if im.mode != "RGB":
                    im = im.convert("RGB")
                im.save(dest, optimize=False)
                time.sleep(0.2)
            v = assets[tid]
            manifest.append({"id": tid, "name": v["name"], "authors": list(v["authors"]), "categories": v["categories"],
                             "group": v.get("category", "").split("/")[0], "tags": v.get("tags", []),
                             "source": f["url"], "license": "CC0 (https://polyhaven.com/license)",
                             **({"resized_from": resized[tid]} if tid in resized else {})})
            print(f"[{n:3d}/{len(ids)}] {tid}", flush=True)
        except Exception as e:
            failed.append((tid, str(e)))
            print(f"[{n:3d}/{len(ids)}] {tid}  FAILED: {e}", flush=True)
    with open(mpath, "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"done: {len(manifest)} textures, {len(failed)} failed {failed}")


if __name__ == "__main__":
    sys.exit(main())
