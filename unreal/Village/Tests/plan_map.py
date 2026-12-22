"""Draw a village plan written by plan_test: the land with its cover and shading, lanes, houses, plants."""
import sys
import numpy as np
from PIL import Image, ImageDraw

src, dst = sys.argv[1:3]
N, HALF, S = 257, 12800.0, 5
rows = {}
buildings, lanes, plants, gardens = [], [], [], []
name = ""
for line in open(src):
    w = line.split()
    if w[0] == "name": name = w[1]
    elif w[0] == "square": square = list(map(float, w[1:]))
    elif w[0] == "start": start = list(map(float, w[1:]))
    elif w[0] == "building": buildings.append(list(map(float, w[1:])))
    elif w[0] == "lane": lanes.append((int(w[1]), np.array(w[2:], float).reshape(-1, 4)))
    elif w[0] == "plant": plants.append(list(map(float, w[1:])))
    elif w[0] == "panel" and w[2] == "-1": gardens.append((int(w[1]), np.array(w[3:18], float)))
    elif w[0] == "height": z = np.array(w[1:], float).reshape(N, N)
    elif w[0] == "cover": c = np.array(w[1:], float).reshape(N, N, 4) / 255
gy, gx = np.gradient(z, 100.0)
light = np.clip(0.75 + 0.9 * (-gx * 0.7 - gy * 0.5), 0.25, 1.35)
soil = np.array([112, 92, 70.0]); cob = np.array([150, 148, 142.0]); trail = np.array([170, 146, 110.0]); grass = np.array([128, 134, 82.0]); rock = np.array([120, 116, 112.0])
img = np.repeat(soil[None, None], N, 0).repeat(N, 1)
for k, col in ((2, grass), (3, rock), (1, trail), (0, cob)):
    img = img * (1 - c[..., k:k + 1]) + col * c[..., k:k + 1]
im = Image.fromarray(np.clip(img * light[..., None], 0, 255).astype(np.uint8)).resize((N * S, N * S), Image.BILINEAR)
d = ImageDraw.Draw(im)
P = lambda x, y: ((x + HALF) / 100 * S, (y + HALF) / 100 * S)
lo = np.floor(z.min() / 200) * 200
for lev in np.arange(lo, z.max(), 200):       # contour lines every 2 m
    a = z > lev
    ys, xs = np.where(a[:-1, :-1] != a[1:, :-1])
    for y, x in zip(ys, xs): d.point(((x + .5) * S, (y + .5) * S), fill=(60, 50, 40))
    ys, xs = np.where(a[:-1, :-1] != a[:-1, 1:])
    for y, x in zip(ys, xs): d.point(((x + .5) * S, (y + .5) * S), fill=(60, 50, 40))
for _, l in lanes:
    for x, y, h, s in l:
        if s: px, py = P(x, y); r = h / 100 * S; d.ellipse((px - r, py - r, px + r, py + r), outline=(220, 60, 40))
for kind, g in gardens:
    if kind in (7, 8): d.line([P(g[0], g[1]), P(g[0] + g[3] * g[12], g[1] + g[4] * g[12])], fill=(70, 66, 60) if kind == 7 else (120, 84, 50), width=2)
cols = [(190, 92, 66), (178, 80, 58), (196, 104, 70), (130, 98, 66), (92, 96, 110), (120, 104, 80)]
for t, x, y, rx, ry, w, dd, decay, st, fl in buildings:
    m, r, n = np.array([x, y]), np.array([rx, ry]), np.array([-ry, rx])
    q = [m + r * w / 2 * a + n * dd / 2 * b for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    col = tuple(int(v * (1 - 0.45 * decay)) for v in cols[int(t)])
    d.polygon([P(*v) for v in q], fill=col, outline=(30, 24, 20))
    d.line([P(*(m - r * w / 2)), P(*(m + r * w / 2))], fill=(30, 24, 20))
    f = m - n * dd / 2; d.line([P(*f), P(*(f - n * 130))], fill=(250, 230, 120), width=2)
for t, x, y, h in plants:
    px, py = P(x, y); r = 3 if t == 2 else 9
    d.ellipse((px - r, py - r, px + r, py + r), fill=(84, 104, 58) if t else (96, 88, 74))
px, py = P(start[0], start[1]); d.ellipse((px - 7, py - 7, px + 7, py + 7), fill=(40, 120, 255))
d.text((8, 8), f"{name}  heights {z.min() / 100:.0f} to {z.max() / 100:.0f} m, {len(buildings)} buildings", fill=(255, 255, 255))
im.save(dst)
