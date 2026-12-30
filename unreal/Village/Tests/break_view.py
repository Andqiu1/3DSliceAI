"""Draw the walls and pieces break_test wrote: front view, lit from the upper left, with the materials' own textures."""
import sys, os
import numpy as np
from PIL import Image, ImageDraw
src, dst, sheet = sys.argv[1], sys.argv[2], sys.argv[3]      # sheet: folder with tex_<k>.png (colour) and hgt_<k>.png
COL = [(140,120,100),(160,80,60),(150,130,100),(170,140,120),(150,150,145),(190,90,50),(130,140,110),(140,140,140),(180,140,90),(130,140,130),(190,130,60),(90,45,30),(150,120,90),(100,80,60),(170,150,120),(130,122,112)]
INSIDE = {253: (205,180,135), 254: (175,95,65), 255: (150,148,142)}      # ShownSandstone and the two after it, in VillageBreak.h
TEX = {}
def tex(k):
    if k not in TEX:
        p = os.path.join(sheet, f"tex_{k}.png")
        TEX[k] = (np.asarray(Image.open(p).convert("RGB"), np.float32), np.asarray(Image.open(os.path.join(sheet, f"hgt_{k}.png")).convert("L"), np.float32)) if os.path.exists(p) else None
    return TEX[k]
W, H, S = 900, 460, 2.6
def draw(meshes):
    img = np.full((H, W, 3), 214, np.float32); zb = np.full((H, W), 1e9, np.float32)
    L = np.array([-0.5, -0.62, 0.6]); L /= np.linalg.norm(L)
    a = np.radians(18); ca, sa = np.cos(a), np.sin(a)         # seen a little from the right and above
    for V, I in meshes:
        x, y, z = V[:, 0], V[:, 1], V[:, 2]
        cx = 290.0
        X = (x - cx) * ca - y * sa * 1.0; D = (x - cx) * sa + y * ca
        Y = z * 0.97 + D * 0.2; D = D * 0.97 - z * 0.2
        px = W / 2 + X * S; py = H + 160 - Y * S
        for t in I.reshape(-1, 3):
            p = np.stack([px[t], py[t]], 1); d = D[t]
            x0, x1 = int(max(0, np.floor(p[:, 0].min()))), int(min(W - 1, np.ceil(p[:, 0].max())))
            y0, y1 = int(max(0, np.floor(p[:, 1].min()))), int(min(H - 1, np.ceil(p[:, 1].max())))
            if x1 < x0 or y1 < y0: continue
            ar = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[1, 1] - p[0, 1]) * (p[2, 0] - p[0, 0])
            if abs(ar) < 1e-6: continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
            w1 = ((gx - p[0, 0]) * (p[2, 1] - p[0, 1]) - (gy - p[0, 1]) * (p[2, 0] - p[0, 0])) / ar
            w2 = ((p[1, 0] - p[0, 0]) * (gy - p[0, 1]) - (p[1, 1] - p[0, 1]) * (gx - p[0, 0])) / ar
            w0 = 1 - w1 - w2
            m = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not m.any(): continue
            zz = w0 * d[0] + w1 * d[1] + w2 * d[2]
            sub = zb[y0:y1 + 1, x0:x1 + 1]; m &= zz < sub
            if not m.any(): continue
            sub[m] = zz[m]
            n = V[t[0], 3:6]
            k = int(V[t[0], 8]); br = V[t[0], 9]; crack = V[t[0], 10]
            tx = tex(k)
            if tx is not None:
                s = (w0 * V[t[0], 6] + w1 * V[t[1], 6] + w2 * V[t[2], 6])[m]; q = (w0 * V[t[0], 7] + w1 * V[t[1], 7] + w2 * V[t[2], 7])[m]
                N = tx[0].shape[0]
                u, v = (s * N).astype(int) % N, (q * N).astype(int) % N
                c = tx[0][v, u]; h = tx[1]
                g = (h[v, (u + 1) % N] - h[v, u - 1]) / 60 + (h[(v + 1) % N, u] - h[v - 1, u]) / 60
                c = c * np.clip(1 + g, .6, 1.4)[:, None]
            else: c = np.array(COL[k] if k < len(COL) else INSIDE.get(k, (150,150,150)), np.float32)[None].repeat(m.sum(), 0)
            if br > 200: c = c * 1.12 + 8
            lit = 0.42 + 0.68 * max(0.0, float(n @ L))
            c = c * lit if not crack else c * 0 + 25
            img[y0:y1 + 1, x0:x1 + 1][m] = c
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
cases, cur, name = [], [], ""
f = open(src)
for line in f:
    if line.startswith("case"): name = line[5:].strip(); cur = []
    elif line.startswith("mesh"):
        _, nv, ni = line.split()
        V = np.array([f.readline().split() for _ in range(int(nv))], float); I = np.array(f.readline().split(), int)
        cur.append((V, I))
    elif line.startswith("end"): cases.append((name, cur))
cols = 3
out = Image.new("RGB", (W * cols, (H + 22) * ((len(cases) + cols - 1) // cols)), (255, 255, 255))
for k, (n, ms) in enumerate(cases):
    x, y = (k % cols) * W, (k // cols) * (H + 22)
    out.paste(draw(ms), (x, y + 22)); ImageDraw.Draw(out).text((x + 6, y + 5), n, fill=(0, 0, 0))
out.save(dst)
