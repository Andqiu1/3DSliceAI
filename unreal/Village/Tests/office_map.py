"""Draw an office park written by `office_test dump <seed> <file>`.

    python office_map.py park.txt park.jpg                 the park from above: streets, blocks, trees, what stands out of doors
    python office_map.py park.txt plaza.jpg --plaza        the same, around the plaza only
    python office_map.py park.txt floors.png --block 0 --levels 0 1     storeys of one block, cut under their ceilings

Colours are only there to tell things apart; the game's textures come from its networks.
"""
import argparse
import math

import numpy as np
from PIL import Image, ImageDraw

HALF = 12800.0
# By the number of the material (enum Material in VillagePlan.h).
COLOURS = {1: (190, 76, 56), 8: (170, 120, 70), 10: (190, 140, 80), 21: (232, 230, 224), 22: (158, 158, 154), 23: (128, 126, 118), 24: (196, 202, 196),
           25: (60, 60, 64), 26: (146, 144, 138), 27: (222, 200, 165), 28: (150, 90, 90), 29: (130, 150, 120), 30: (200, 190, 170), 31: (210, 205, 195),
           32: (180, 130, 80), 33: (165, 125, 85), 34: (120, 115, 108), 35: (215, 205, 180), 36: (110, 130, 150), 37: (130, 140, 140), 38: (150, 80, 40),
           39: (120, 200, 230)}


def read(path):
    park = dict(panels=[], buildings=[], plants=[])
    for line in open(path):
        key, _, rest = line.partition(" ")
        v = rest.split()
        if key == "panel":
            f = list(map(float, v[5:20]))
            n = int(v[20])
            park["panels"].append(dict(kind=int(v[0]), block=int(v[1]), front=int(v[2]), core=int(v[4]), w=f[0], h=f[1], t=f[2], o=np.array(f[3:6]),
                                       U=np.array(f[6:9]), V=np.array(f[9:12]), N=np.array(f[12:15]),
                                       openings=[tuple(map(float, v[21 + 4 * i: 25 + 4 * i])) for i in range(n)]))
        elif key == "building":
            park["buildings"].append(list(map(float, v)))
        elif key == "plant":
            park["plants"].append(list(map(float, v)))
        elif key == "cover":
            park["cover"] = np.array(list(map(int, v)), dtype=np.uint8).reshape(-1, 4)
        elif key in ("square", "start"):
            park[key] = list(map(float, v))
    return park


def corners(p):
    return [p["o"] + p["U"] * (p["w"] * a) + p["V"] * (p["h"] * c) - p["N"] * (p["t"] * e) for a in (0, 1) for c in (0, 1) for e in (0, 1)]


def hull(points):
    points = sorted(map(tuple, points))

    def half(row):
        out = []
        for q in row:
            while len(out) >= 2 and (out[-1][0] - out[-2][0]) * (q[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0]) <= 0:
                out.pop()
            out.append(q)
        return out
    return half(points)[:-1] + half(points[::-1])[:-1]


def from_above(park, out, plaza):
    scale = 8                                       # pixels to a metre
    n = int(round(math.sqrt(len(park["cover"]))))
    cover = park["cover"].reshape(n, n, 4).astype(float) / 255
    colours = np.array([[70, 70, 74], [168, 164, 156], [96, 128, 70], [120, 112, 104]], float)      # asphalt, paving, grass, rock
    total = cover.sum(2, keepdims=True)
    land = (cover @ colours + np.clip(1 - total, 0, 1) * np.array([110, 96, 80.0])) / np.maximum(1, total)
    picture = Image.fromarray(np.clip(land, 0, 255).astype(np.uint8)).resize((n * scale, n * scale), Image.BILINEAR)
    d = ImageDraw.Draw(picture)

    def px(x, y):
        return ((x + HALF) / 100 * scale, (y + HALF) / 100 * scale)
    for i, b in enumerate(park["buildings"]):
        mx, my, rx, ry, w, deep, storeys = b[:7]
        box = [px(mx + sx * rx * w / 2 - sy * ry * deep / 2, my + sx * ry * w / 2 + sy * rx * deep / 2) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        d.polygon(box, fill=(60 + 30 * int(storeys), 60 + 26 * int(storeys), 90), outline=(20, 20, 20))
        d.text(px(mx, my), "%d: %d storeys" % (i, storeys), fill=(255, 255, 255))
        d.ellipse([px(b[8] - 50, b[9] - 50), px(b[8] + 50, b[9] + 50)], fill=(255, 220, 0))          # its door
    for p in park["plants"]:
        x, y = px(p[1], p[2])
        r = 14 if p[0] < 2 else 6
        d.ellipse([x - r, y - r, x + r, y + r], fill=(30, 70, 30) if p[0] < 2 else (60, 100, 40))
    for p in park["panels"]:
        if p["block"] >= 0:
            continue
        shape = hull([px(c[0], c[1]) for c in corners(p)])
        if len(shape) >= 3:
            d.polygon(shape, fill=COLOURS.get(p["core"], (255, 0, 255)), outline=(0, 0, 0))
    start = park["start"]
    d.ellipse([px(start[0] - 60, start[1] - 60), px(start[0] + 60, start[1] + 60)], fill=(255, 0, 0))    # where one begins
    if plaza:
        x, y = px(park["square"][0], park["square"][1])
        picture = picture.crop((int(x - 300), int(y - 300), int(x + 300), int(y + 300))).resize((1800, 1800), Image.BILINEAR)
    picture.save(out, quality=90)


def storeys(park, out, which, levels):
    scale, margin = 0.9, 60                         # pixels to a centimetre
    b = park["buildings"][which]
    middle, right, wide, deep, floor = np.array(b[0:2]), np.array(b[2:4]), b[4], b[5], b[7]
    into = np.array([-right[1], right[0]])
    corner = middle - right * wide / 2 - into * deep / 2
    sheets = []
    for level in levels:
        sheet = Image.new("RGB", (int(wide * scale) + 2 * margin, int(deep * scale) + 2 * margin), (250, 250, 248))
        d = ImageDraw.Draw(sheet, "RGBA")
        z0, z1 = floor + level * 340, floor + level * 340 + 284

        def px(p):
            q = np.array(p[:2]) - corner
            return (margin + q.dot(right) * scale, margin + (deep - q.dot(into)) * scale)
        mine = sorted([p for p in park["panels"] if p["block"] == which], key=lambda p: (abs(p["N"][2]) < 0.5, p["o"][2]))
        for p in mine:
            zs = [c[2] for c in corners(p)]
            flat = abs(p["N"][2]) > 0.5
            if flat and p["kind"] in (1, 2):                       # floors and roofs: only the one under foot
                if abs(max(zs) - z0) > 3:
                    continue
            elif min(zs) > z1 - 60 or max(zs) < z0 + 2:            # the beams under the ceiling are left out
                continue
            colour = COLOURS.get(p["core"], (200, 100, 200))
            if flat:
                shape = [px(p["o"] + p["U"] * (p["w"] * a) + p["V"] * (p["h"] * c)) for a, c in ((0, 0), (1, 0), (1, 1), (0, 1))]
                if p["kind"] in (1, 2):
                    d.polygon(shape, fill=COLOURS.get(p["front"], (230, 230, 225)) + (90,))
                    for o in p["openings"]:
                        d.polygon([px(p["o"] + p["U"] * a + p["V"] * c) for a, c in ((o[0], o[1]), (o[2], o[1]), (o[2], o[3]), (o[0], o[3]))],
                                  fill=(250, 250, 248, 255), outline=(90, 90, 90, 255))
                else:
                    d.polygon(shape, fill=colour + (255,), outline=(40, 40, 40, 255))
                continue
            # Something upright: where it stands, with its doorways left open and a blue line for each window.
            doorway = [o for o in p["openings"] if o[1] < 10 and o[3] >= 180]
            runs = [(0, p["w"])]
            for o in doorway:
                runs = [r for a, c in runs for r in ((a, min(c, o[0])), (max(a, o[2]), c)) if r[1] > r[0]]
            for a, c in runs:
                d.polygon([px(p["o"] + p["U"] * u - p["N"] * (p["t"] * e)) for u, e in ((a, 0), (c, 0), (c, 1), (a, 1))], fill=colour + (255,), outline=(20, 20, 20, 255))
            for o in p["openings"]:
                if o not in doorway:
                    d.line([px(p["o"] + p["U"] * o[0] - p["N"] * p["t"] / 2), px(p["o"] + p["U"] * o[2] - p["N"] * p["t"] / 2)], fill=(90, 170, 230, 255), width=3)
        d.text((8, 8), "block %d, storey %d" % (which, level), fill=(0, 0, 0, 255))
        sheets.append(sheet)
    whole = Image.new("RGB", (sum(s.width for s in sheets), max(s.height for s in sheets)), (255, 255, 255))
    x = 0
    for s in sheets:
        whole.paste(s, (x, 0))
        x += s.width
    whole.save(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("park")
    ap.add_argument("out")
    ap.add_argument("--plaza", action="store_true", help="only the plaza and what is around it")
    ap.add_argument("--block", type=int, help="draw storeys of this block instead of the park")
    ap.add_argument("--levels", type=int, nargs="*", default=[0])
    a = ap.parse_args()
    if a.block is None:
        from_above(read(a.park), a.out, a.plaza)
    else:
        storeys(read(a.park), a.out, a.block, a.levels)
