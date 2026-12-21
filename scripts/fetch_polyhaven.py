"""Download a varied set of CC0 diffuse maps from Poly Haven (https://polyhaven.com) as training textures.

    python -I scripts/fetch_polyhaven.py --out assets/polyhaven --count 150

Picks the textures evenly across Poly Haven's material groups (stone, brick, ground, wood, ...), seeded so the
same set is chosen every time, skips non-square ones, downloads each 1k diffuse PNG, checks its size and MD5
against what the API lists, and decodes it as a last check.  Writes <id>_diff.png and manifest.json (name, author,
categories, source URL, licence).  All Poly Haven assets are CC0.  The images are not meant to be committed to
git (about 2 MB each): run this script to get them.  Downloads are resumable: files already there are kept.

    python -I scripts/fetch_polyhaven.py --out assets/polyhaven --maps disp            # height of every texture
    python -I scripts/fetch_polyhaven.py --out assets/polyhaven --maps nor --ids a,b   # normals of a few

With --maps, the textures already in manifest.json (or --ids) get more of their maps: disp (16-bit height, written
as <id>_disp.png) or nor (OpenGL normal map, <id>_nor.png), the 1k PNGs, size- and MD5-checked and stored
byte for byte as Poly Haven serves them (no re-encoding, so 16-bit heights keep their precision).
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
                    raise ValueError(f"unexpected size {im.size}")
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
    ids = choose(assets, a.count, a.seed)
    print(f"{len(assets)} textures listed, taking {len(ids)}", flush=True)
    manifest, failed = [], []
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
                    raise ValueError(f"unexpected size {im.size}")
                if im.mode != "RGB":
                    im = im.convert("RGB")
                im.save(dest, optimize=False)
                time.sleep(0.2)
            v = assets[tid]
            manifest.append({"id": tid, "name": v["name"], "authors": list(v["authors"]), "categories": v["categories"],
                             "group": v.get("category", "").split("/")[0], "tags": v.get("tags", []),
                             "source": f["url"], "license": "CC0 (https://polyhaven.com/license)"})
            print(f"[{n:3d}/{len(ids)}] {tid}", flush=True)
        except Exception as e:
            failed.append((tid, str(e)))
            print(f"[{n:3d}/{len(ids)}] {tid}  FAILED: {e}", flush=True)
    with open(os.path.join(a.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"done: {len(manifest)} textures, {len(failed)} failed {failed}")


if __name__ == "__main__":
    sys.exit(main())
