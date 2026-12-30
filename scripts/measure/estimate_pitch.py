"""Estimate the pitch of regular structure for every exemplar, and draw overlays to check it by eye.

    python scripts/measure/estimate_pitch.py                       # all of assets/materials/ and assets/polyhaven/
    python scripts/measure/estimate_pitch.py --names floor_tiles_08,brick_wall_12

Writes to --out (default runs/pitch/):
  pitch.json        per texture and axis: pitch (px of the 1024 px exemplar), score, consistent, kind, phase
  pitch_NN.png      contact sheets; each tile is the exemplar with lines at the estimated pitch
                    (red: strong vertical lines, orange: weak; cyan: strong horizontal lines, yellow: weak)
                    and under it: name, pitch x, pitch y, kind x / kind y
  a table on stdout

The check: do the lines fall on the joints (brick courses, tile gaps, plank edges)?  The vertical lines are
drawn through the middle of one course, so on running bond they hit the joints of every other course.
"""
import argparse, glob, json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from texsynth.pitch import estimate

COLORS = {"x": {"strong": (255, 40, 40), "weak": (255, 150, 0)}, "y": {"strong": (0, 220, 255), "weak": (255, 235, 0)}}


def find_textures(root, names):
    paths = sorted(glob.glob(os.path.join(root, "materials", "*_diff.png")) + glob.glob(os.path.join(root, "polyhaven", "*_diff.png")))
    out = {os.path.basename(p)[:-len("_diff.png")]: p for p in paths}
    if names:
        missing = [n for n in names if n not in out]
        if missing:
            sys.exit(f"unknown textures: {missing}")
        out = {n: out[n] for n in names}
    return out


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                   # old Pillow
        return ImageFont.load_default()


def draw_tile(im, r, tile):
    s = tile / im.width
    t = im.resize((tile, tile), Image.LANCZOS).convert("RGBA")
    ov = Image.new("RGBA", t.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for axis in "xy":
        a = r[axis]
        if a["kind"] == "none" or a["phase"] is None:
            continue
        col = COLORS[axis][a["kind"]] + (170,)
        k = 0
        while True:
            pos = (a["phase"] + k * a["pitch"]) * s
            if pos >= tile:
                break
            d.line([(pos, 0), (pos, tile)] if axis == "x" else [(0, pos), (tile, pos)], fill=col, width=1)
            k += 1
    return Image.alpha_composite(t, ov).convert("RGB")


def fmt(a):
    return "-" if a["pitch"] is None or a["kind"] == "none" else f"{a['pitch']:.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="assets")
    ap.add_argument("--out", default="runs/pitch")
    ap.add_argument("--names", default="")
    ap.add_argument("--tile", type=int, default=320)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--rows", type=int, default=4)
    a = ap.parse_args()

    textures = find_textures(a.root, [n for n in a.names.split(",") if n])
    os.makedirs(a.out, exist_ok=True)
    results, tiles = {}, []
    f_small, strip = font(13), 34
    for i, (name, path) in enumerate(textures.items()):
        im = Image.open(path).convert("RGB")
        r = estimate(np.asarray(im, dtype=np.float64) / 255)
        results[name] = r
        print(f"{name:34s} x {fmt(r['x']):>4s} ({r['x']['kind']:6s} {r['x']['score']:.3f})   y {fmt(r['y']):>4s} ({r['y']['kind']:6s} {r['y']['score']:.3f})", flush=True)
        tile = Image.new("RGB", (a.tile, a.tile + strip), (20, 20, 20))
        tile.paste(draw_tile(im, r, a.tile), (0, 0))
        d = ImageDraw.Draw(tile)
        d.text((4, a.tile + 2), name[:34], fill=(255, 255, 255), font=f_small)
        d.text((4, a.tile + 18), f"x {fmt(r['x'])} {r['x']['kind']}   y {fmt(r['y'])} {r['y']['kind']}", fill=(200, 200, 200), font=f_small)
        tiles.append(tile)

    json.dump(results, open(os.path.join(a.out, "pitch.json"), "w"), indent=1)
    per = a.cols * a.rows
    for old in glob.glob(os.path.join(a.out, "pitch_*.png")):
        os.remove(old)
    for pg in range((len(tiles) + per - 1) // per):
        sheet = Image.new("RGB", (a.cols * a.tile, a.rows * (a.tile + strip)), (20, 20, 20))
        for j, t in enumerate(tiles[pg * per:(pg + 1) * per]):
            sheet.paste(t, ((j % a.cols) * a.tile, (j // a.cols) * (a.tile + strip)))
        sheet.save(os.path.join(a.out, f"pitch_{pg + 1:02d}.png"))
    kinds = [r[ax]["kind"] for r in results.values() for ax in "xy"]
    print(f"\n{len(results)} textures; axes: strong {kinds.count('strong')}, weak {kinds.count('weak')}, none {kinds.count('none')}")
    print(f"wrote {a.out}/pitch.json and {(len(tiles) + per - 1) // per} sheets")


if __name__ == "__main__":
    main()
