"""Train ONE generator plus an exemplar encoder on many textures, so any new texture can be encoded in a
single step (and then optionally refined with scripts/fit_texture.py).

    python scripts/train_universal.py --data assets/polyhaven --steps 30000 --out runs/universal

Every step: pick textures; for each, one exemplar crop A (the target) and another crop B of the same
texture (what the encoder sees).  code = encoder(B); the generator, given noise and that code, must
produce something whose statistics match A.  The same random rotation/flip and colour change is applied
to A and B, so the code also carries orientation and colour, and every texture appears in many variants.
Held-out textures (never trained on) are listed in <out>/holdout.json and encoded in the sample montages.
"""
import argparse, glob, json, os, random, sys, time
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from texsynth import checkpoint
from texsynth.data import map_path
from texsynth.device import pick_device
from texsynth.encoder import ExemplarEncoder
from texsynth.loss import VGGSlicedLoss, spectrum_loss, patchiness_loss, color_stats_loss, autocorr_loss
from texsynth.model import Generator, GenConfig
from texsynth.region import generate_region
from train import noise_batch, noise_batch_layout, random_align, ALIGN

ORIGINALS = "soil,pine,dark_rock,marble,osb,desert_sand,carved_layer_stack"      # trail is kept out for testing


def load_u8(path):
    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy()).permute(2, 0, 1).contiguous()


def hue_matrix(theta):
    """Rotation of RGB about the grey axis by theta."""
    c, s = np.cos(theta), np.sin(theta)
    k = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]]) / np.sqrt(3.0)
    return torch.tensor(c * np.eye(3) + (1 - c) / 3.0 * np.ones((3, 3)) + s * k, dtype=torch.float32)


def crop(ex_u8, size, dy, dx):
    """Wrap-around crop (the materials tile), uint8 -> float [0, 1]."""
    return torch.roll(ex_u8, (-dy, -dx), (1, 2))[:, :size, :size].float() / 255.0


class Aug:
    """One random orientation + colour change, applied identically to the target crop and the encoder crop."""
    def __init__(self, rng, color=0.3):
        self.k = rng.randrange(4); self.flip = rng.random() < 0.5
        self.M = hue_matrix(rng.uniform(0, 2 * np.pi)) if rng.random() < color else None
        self.gain = rng.uniform(0.8, 1.2) if self.M is not None else 1.0

    def __call__(self, x):
        x = torch.rot90(x, self.k, (1, 2))
        if self.flip:
            x = x.flip(2)
        if self.M is not None:
            x = (torch.einsum("ij,jhw->ihw", self.M, x) * self.gain).clamp(0, 1)
        return x


def montage(model, enc, exemplars, names, seed, device, size=256):
    """Row 1: generated from the encoded exemplar; row 2: exemplar crop."""
    m = Image.new("RGB", (size * len(names), 2 * size))
    for i, n in enumerate(names):
        img = exemplars[n].float() / 255.0
        code = enc.encode(img)
        g = generate_region(model, seed, 0, 0, size, size, device=device, code=code)
        m.paste(Image.fromarray(g), (size * i, 0))
        e = (img[:, :size, :size].permute(1, 2, 0) * 255).round().byte().numpy()
        m.paste(Image.fromarray(e), (size * i, size))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="assets/polyhaven", help="folder of <name>_diff.png training textures")
    ap.add_argument("--originals", default=ORIGINALS, help="assets/<name>_diff.png textures to add ('' for none)")
    ap.add_argument("--holdout", type=int, default=12, help="how many of --data are never trained on")
    ap.add_argument("--names", default="", help="train only on these textures of --data (comma-separated names)")
    ap.add_argument("--hold-names", default="", help="hold out exactly these textures (overrides --holdout)")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--enc-crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--widths", default="256,160,112")
    ap.add_argument("--coarse", default="4:8,16:8,64:8")
    ap.add_argument("--w-vgg", type=float, default=1.0)
    ap.add_argument("--w-color", type=float, default=1.0)
    ap.add_argument("--w-spec", type=float, default=0.02)
    ap.add_argument("--w-patchy", type=float, default=0.3)
    ap.add_argument("--w-ac", type=float, default=0.0, help="weight of the autocorrelation loss (structure size)")
    ap.add_argument("--ac-lag", type=int, default=96, help="largest lag (px) the autocorrelation loss looks at")
    ap.add_argument("--enc-ac", type=int, default=0, help="autocorrelation lags the encoder reads (0 = VGG statistics only)")
    ap.add_argument("--layout-ch", type=int, default=0, help="channels of the layout network's output (0 = no layout network)")
    ap.add_argument("--layout-width", type=int, default=64)
    ap.add_argument("--lattice", action="store_true", help="add the brick / plank / tile lattice input channels")
    ap.add_argument("--color-aug", type=float, default=0.3, help="probability of a random hue rotation / gain")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--prefetch", type=int, default=3, help="steps of noise/crops prepared ahead in background threads")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    a.device = pick_device(a.device)
    if a.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(a.data, "*_diff.png")))
    byname = {os.path.basename(p)[:-9]: p for p in paths}
    if a.hold_names:
        held = [byname[n] for n in a.hold_names.split(",")]
    else:
        held = sorted(random.Random(99).sample(paths, a.holdout)) if a.holdout else []
    keep = set(a.names.split(",")) if a.names else set(byname)
    tex = {n: p for n, p in byname.items() if p not in held and n in keep}
    for n in filter(None, a.originals.split(",")):
        tex[n] = map_path(n, "diff")
    hold = {os.path.basename(p)[:-9]: p for p in held}
    json.dump({"holdout": sorted(hold), "train": sorted(tex)}, open(os.path.join(a.out, "holdout.json"), "w"), indent=1)
    exemplars = {n: load_u8(p) for n, p in tex.items()}
    hold_ex = {n: load_u8(p) for n, p in hold.items()}
    names = sorted(exemplars)
    print(f"{len(names)} training textures, {len(hold_ex)} held out, device {a.device}", flush=True)

    cfg = GenConfig(n_textures=1, coarse=tuple(tuple(int(v) for v in c.split(":")) for c in a.coarse.split(",")),
                    widths=tuple(int(w) for w in a.widths.split(",")), lattice=a.lattice,
                    layout_ch=a.layout_ch, layout_width=a.layout_width)
    torch.manual_seed(0); rng = random.Random(0)
    model = Generator(cfg).to(a.device)
    vgg = VGGSlicedLoss().to(a.device)
    enc = ExemplarEncoder(cfg.embed_dim, ac_lags=a.enc_ac, crop=a.enc_crop).attach(vgg).to(a.device)
    assert not a.enc_ac or a.enc_crop >= 2 * a.enc_ac + 2, "--enc-crop must be at least 2 * --enc-ac + 2"
    params = list(model.parameters()) + enc.parameters_()
    print(f"generator {model.n_params():,} params, receptive field ~{model.receptive_field()} px; "
          f"encoder {sum(p.numel() for p in enc.parameters_()):,} params, {cfg.in_ch} input channels", flush=True)
    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.05)
    state_path = os.path.join(a.out, "state.pt")
    start = 0
    if a.resume and os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu")
        model.load_state_dict(st["model"]); enc.load_state_dict(st["enc"])
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); start = st["step"]
        print(f"resumed from step {start}", flush=True)

    def save_model():
        enc.eval(); model.eval()
        with torch.no_grad():
            codes = {n: enc.encode(x.float() / 255.0).cpu() for n, x in {**exemplars, **hold_ex}.items()}
        checkpoint.save(os.path.join(a.out, "model.pt"), model.cpu(), ["_none"], a.seed, codes, enc)
        model.to(a.device).train(); enc.train()

    t0 = time.time()
    n_out = a.patch - ALIGN

    def make_batch(step):
        """Everything for one step that needs no GPU (noise, lattice, crops, augmentation), as a pure function
        of the step, so a few steps can be prepared in background threads while the GPU works."""
        r = random.Random(a.seed * 1_000_003 + step)
        idx = [names[r.randrange(len(names))] for _ in range(a.batch)]
        if cfg.layout_ch:
            z, c, zl, lay = noise_batch_layout(model, a.seed, a.batch, a.patch, r, "cpu")
        else:
            (z, c), zl, lay = noise_batch(model, a.seed, a.batch, a.patch, r, "cpu"), None, None
        refs, encs = [], []
        for n in idx:
            ex = exemplars[n]; _, H, W = ex.shape
            aug = Aug(r, a.color_aug)
            refs.append(aug(crop(ex, n_out, r.randrange(H), r.randrange(W))))
            encs.append(aug(crop(ex, a.enc_crop, r.randrange(H), r.randrange(W))))
        return z, c, torch.stack(refs), torch.stack(encs), r, zl, lay

    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=a.prefetch)
    pending = {s_: pool.submit(make_batch, s_) for s_ in range(start + 1, min(start + 1 + a.prefetch, a.steps + 1))}
    for step in range(start + 1, a.steps + 1):
        z, c, ref, xb, rng, zl, lay = pending.pop(step).result()
        if step + a.prefetch <= a.steps:
            pending[step + a.prefetch] = pool.submit(make_batch, step + a.prefetch)
        z, ref, xb = z.to(a.device, non_blocking=True), ref.to(a.device), xb.to(a.device)
        zl = None if zl is None else zl.to(a.device)
        code = enc(xb)
        gen = model(z, code, zl=zl, lay=lay)[..., c:c + a.patch, c:c + a.patch]
        gen = random_align(gen, rng)
        l_vgg = vgg(gen, ref)
        l_col = color_stats_loss(gen, ref)
        l_spec = spectrum_loss(gen, ref)
        l_pat = patchiness_loss(gen, ref)
        l_ac = autocorr_loss(gen, ref, a.ac_lag) if a.w_ac else torch.zeros((), device=a.device)
        loss = a.w_vgg * l_vgg + a.w_color * l_col + a.w_spec * l_spec + a.w_patchy * l_pat + a.w_ac * l_ac
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        if step % 100 == 0 or step == 1:
            print(f"step {step:6d}  loss {loss.item():.4f} (vgg {l_vgg.item():.4f} col {l_col.item():.4f} "
                  f"spec {l_spec.item():.3f} patchy {l_pat.item():.3f} ac {l_ac.item():.3f})  {time.time()-t0:6.0f}s", flush=True)
        if step % 500 == 0 or step == a.steps:
            torch.save({"model": model.state_dict(), "enc": enc.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step}, state_path)
        if step % 1000 == 0 or step == a.steps:
            save_model()
            model.eval(); enc.eval()
            with torch.no_grad():
                show = {n: hold_ex[n] for n in sorted(hold_ex)[:8]}
                show.update({n: exemplars[n] for n in names[:4]})
                montage(model, enc, show, list(show), a.seed, a.device).save(os.path.join(a.out, f"samples_{step:06d}.png"))
            model.train(); enc.train()


if __name__ == "__main__":
    main()
