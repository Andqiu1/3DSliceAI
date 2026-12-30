"""What the wall on the first page of the site needs: the game's network for walls, and a brick wall for it to break.

    python scripts/web/make_wall_web.py
    python scripts/web/make_wall_web.py --first      only the blow the page opens with

Writes to pages/assets/wall:
  model.bin, model.json   models/village/panel.pt as float16, every convolution as PyTorch stores it, then its biases.
                          pages/assets/wall-net.js runs it (tests/test_wall_web.py compares the two).
  wall.jpg                a wall laid from single bricks of one photograph (random_bricks_thick from Poly Haven, CC0), 4 px a centimetre
  wall.json               which brick each cell of 4 cm belongs to, and the blow the wall has had when the page opens (worked out by the
                          page's own code, which needs node)

wall_first.jpg, the picture for readers without scripts, is a picture of the page's own drawing after that blow.  The ground comes
from scripts/web/make_figures_web.py ground.

The game lays its brick walls the same way (scripts/unreal/export_village_photos.py).  Here every joint lies on the border of a cell, so that
a brick is always a whole number of cells.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
CELL, PX = 4, 4                                  # centimetres a cell, pixels a centimetre
WIDE, HIGH = 90, 46                              # cells: 3.6 m by 1.84 m
LONG, TALL = 6, 2                                # cells of a brick: 24 by 8 cm
PHOTO, PHOTO_CM = "random_bricks_thick", 200.0
MORTAR = np.array([0.30, 0.275, 0.24], "float32")
FIRST = (52.5, 21.5, "heavy")                    # the blow the page opens with, in cells

FIRST_JS = """
const fs = require("fs"), [A, dir, x, y, power] = process.argv.slice(1);
require(A + "/wall-net.js"); require(A + "/wall.js");
const b = fs.readFileSync(dir + "/model.bin"), net = new WallNet(JSON.parse(fs.readFileSync(dir + "/model.json")), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
const data = JSON.parse(fs.readFileSync(dir + "/wall.json")), wall = new WallModel(data), p = WallModel.HAMMER[power], on = (a) => [...a].flatMap((v, d) => (v ? [d] : []));
const seen = wall.features(+x, +y, p), r = wall.apply(+x, +y, p, seen, net.run(seen.input));
data.first = { x: +x, y: +y, power: p, pieces: [...r.pieces, ...r.late], gone: on(wall.solid.map((v) => 1 - v)), right: on(wall.right), below: on(wall.below) };
fs.writeFileSync(dir + "/wall.json", JSON.stringify(data));
console.log("first blow:", data.first.pieces.length, "pieces");
"""


def export_net(out):
    import torch
    from texsynth import panelnet
    net = panelnet.load(os.path.join(ROOT, "models", "village", "panel.pt"))
    weights, layers, at = [], [], 0
    for name, m in net.named_modules():
        if not isinstance(m, torch.nn.Conv2d):
            continue
        w, b = m.weight.detach().numpy(), m.bias.detach().numpy()
        layers.append({"name": name, "in": w.shape[1], "out": w.shape[0], "size": w.shape[2], "stride": m.stride[0], "at": at})
        at += w.size + b.size
        weights += [w.ravel(), b]
    data = np.concatenate(weights).astype(np.float16)
    if not np.isfinite(data).all():
        raise SystemExit("a weight does not fit in float16")
    data.tofile(os.path.join(out, "model.bin"))
    with open(os.path.join(out, "model.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"widths": list(net.widths), "params": int(at), "layers": layers}, fh, separators=(",", ":"))
    print(f"model.bin: {at:,} parameters, {data.nbytes / 1e6:.2f} MB")


def lay(rng):
    """The brick of every cell, row 0 at the top."""
    brick, n = np.zeros((HIGH, WIDE), int), 0
    boxes = []
    for r in range(HIGH // TALL):
        x = -LONG + (LONG // 2 if r % 2 else 0)
        while x < WIDE:
            end = x + LONG + int(rng.choice([-1, 0, 0, 0, 0, 1])) if x >= 0 else x + LONG
            # the next joint goes back to the pattern, so that the rows stay shifted by half a brick
            nominal = (LONG // 2 if r % 2 else 0) + LONG * round((end - (LONG // 2 if r % 2 else 0)) / LONG)
            end = nominal + max(-1, min(1, end - nominal))
            a, b = max(0, x), min(WIDE, end)
            if b > a:
                brick[r * TALL:(r + 1) * TALL, a:b] = n
                boxes.append((x, r * TALL, end, (r + 1) * TALL)); n += 1
            x = end
    return brick, boxes


def picture(boxes, rng):
    photos = os.path.join(ROOT, "unreal", "Village", "Photos")
    colour = np.asarray(Image.open(os.path.join(photos, PHOTO + "_diff.jpg")).convert("RGB"), "float32") / 255
    height = np.asarray(Image.open(os.path.join(photos, PHOTO + "_disp.png")).convert("L"), "float32") / 255
    k = 1024 / PHOTO_CM                                                # pixels of the photograph a centimetre
    units = [u for u in json.load(open(os.path.join(photos, "units.json")))[PHOTO] if (u[2] - u[0]) / k > 15 and (u[3] - u[1]) / k > 5 and min(u) >= 0 and max(u) <= 1024]
    W, H, c = WIDE * CELL * PX, HIGH * CELL * PX, CELL * PX
    img = np.empty((H, W, 3), "float32"); img[:] = MORTAR * (1 + 0.05 * rng.standard_normal((H, W, 1)).astype("float32"))
    top = np.full((H, W), 0.30, "float32") + 0.012 * rng.standard_normal((H, W)).astype("float32")
    last = []
    for (x0, y0, x1, y1) in boxes:
        pick = [i for i in range(len(units)) if i not in last]
        i = int(rng.choice(pick)); last = (last + [i])[-24:]
        a, b, d, e = units[i]
        w, h, m = (x1 - x0) * c, (y1 - y0) * c, 2                      # m: half a joint, in pixels
        cut = 5                                                        # the joint of the photograph stays out
        box = (a + cut, b + cut, d - cut, e - cut)
        put = lambda src, mode: np.asarray(Image.fromarray(src).crop(box).resize((w - 2 * m, h - 2 * m), Image.LANCZOS))
        tile = np.dstack([put(colour[..., ch], None) for ch in range(3)]); rel = put(height, None)
        if rng.random() < 0.5:
            tile, rel = tile[:, ::-1], rel[:, ::-1]
        # rounded, uneven rim
        yy, xx = np.mgrid[0:rel.shape[0], 0:rel.shape[1]]
        rim = np.minimum(np.minimum(xx, rel.shape[1] - 1 - xx), np.minimum(yy, rel.shape[0] - 1 - yy)).astype("float32")
        rough = np.asarray(Image.fromarray(rng.random((rel.shape[0] // 5 + 2, rel.shape[1] // 5 + 2)).astype("float32")).resize(rel.shape[::-1], Image.BICUBIC))
        alpha = np.clip((rim + 0.6 - 2.6 * rough) / 1.6, 0, 1)
        X, Y = x0 * c + m, y0 * c + m
        l, r_ = max(0, -X), min(rel.shape[1], W - X)
        if r_ <= l:
            continue
        s, t = np.s_[Y:Y + rel.shape[0], X + l:X + r_], np.s_[:, l:r_]
        tone = float(rng.normal(1.0, 0.07))
        al = alpha[t]
        img[s] = img[s] * (1 - al[..., None]) + tile[t] * tone * al[..., None]
        dome = np.clip(rim / 7, 0, 1)
        top[s] = top[s] * (1 - al) + (0.55 + 0.30 * (rel - rel.mean()) + 0.12 * dome)[t] * al
    gy, gx = np.gradient(np.asarray(Image.fromarray(top).resize((W, H))) * 13)
    n = np.dstack([-gx, -gy, np.ones_like(gx)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    sun = np.array([-0.5, -0.62, 0.62]); sun = sun / np.linalg.norm(sun)
    light = 0.42 + 0.95 * np.clip((n * sun).sum(2), 0, 1)
    out = np.clip(img * light[..., None] * 1.12, 0, 1)
    return Image.fromarray((out * 255 + 0.5).astype("uint8"))


def first_blow(out):
    subprocess.run(["node", "-e", FIRST_JS, "--", os.path.abspath(os.path.join(ROOT, "pages", "assets")), os.path.abspath(out), *map(str, FIRST)], check=True)


def main():
    ap = argparse.ArgumentParser(description="The game's wall network and a brick wall, for the first page of the site.")
    ap.add_argument("--out", default=os.path.join(ROOT, "pages", "assets", "wall"))
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--first", action="store_true", help="only work out the blow the page opens with")
    a = ap.parse_args()
    if a.first:
        return first_blow(a.out)
    os.makedirs(a.out, exist_ok=True)
    export_net(a.out)
    rng = np.random.default_rng(a.seed)
    brick, boxes = lay(rng)
    picture(boxes, rng).save(os.path.join(a.out, "wall.jpg"), quality=84, optimize=True, progressive=True)
    with open(os.path.join(a.out, "wall.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"wide": WIDE, "high": HIGH, "cell": CELL, "bricks": len(boxes), "brick": brick.ravel().tolist()}, fh, separators=(",", ":"))
    first_blow(a.out)
    print("wall:", brick.shape, len(boxes), "bricks,", os.path.getsize(os.path.join(a.out, "wall.jpg")) // 1000, "KB")


if __name__ == "__main__":
    main()
