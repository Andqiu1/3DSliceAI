"""Train one texture (diffuse only on Day 1).

    python scripts/train.py --texture pine --steps 3000
"""
import argparse, os, sys, time, random
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from texsynth.data import load_exemplar, map_path
from texsynth.model import Generator, GenConfig
from texsynth.noise import noise_field
from texsynth.loss import multiscale_swd, fit_whiteners
from texsynth.region import generate_region

def noise_batch(model, seed, bs, patch, rng, device):
    """Noise windows for `bs` output patches of size `patch` at random far-apart positions.

    Patch origins are multiples of the stride so every window has the same shape; the
    network is a fixed function of absolute coordinates, so this loses nothing.
    Returns (noise, crop) where crop = offset of the patch inside the network output."""
    S = model.stride
    ax0, ax1 = model.in_range(0, patch)
    ay0, ay1 = model.in_range(0, patch)
    ox0, _ = model.out_range(ax0, ax1)
    zs = []
    for _ in range(bs):
        px, py = S * rng.randint(-2**38, 2**38), S * rng.randint(-2**38, 2**38)
        zs.append(noise_field(seed, px // S + ax0, py // S + ay0, ax1 - ax0, ay1 - ay0,
                              model.cfg.noise_ch))
    return torch.stack(zs).to(device), -ox0


def exemplar_batch(ex, bs, patch, rng):
    """Random wrap-around crops (the Poly Haven materials tile)."""
    _, H, W = ex.shape
    out = []
    for _ in range(bs):
        dy, dx = rng.randrange(H), rng.randrange(W)
        out.append(torch.roll(ex, (-dy, -dx), (1, 2))[:, :patch, :patch])
    return torch.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texture", default="pine")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--white-eps", type=float, default=1e-2, help="patch whitening strength (0 = off)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join("runs", a.texture)
    os.makedirs(out, exist_ok=True)

    torch.manual_seed(0); rng = random.Random(0)
    ex = load_exemplar(map_path(a.texture, "diff"))
    wh = fit_whiteners(ex, eps=a.white_eps) if a.white_eps > 0 else None
    model = Generator(GenConfig()).to(a.device)
    print(f"params {model.n_params():,}  receptive field ~{model.receptive_field()} px  device {a.device}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.05)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        z, c = noise_batch(model, a.seed, a.batch, a.patch, rng, a.device)
        gen = model(z)[..., c:c + a.patch, c:c + a.patch]
        ref = exemplar_batch(ex, a.batch, a.patch, rng).to(a.device)
        loss = multiscale_swd(gen, ref, wh)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % 100 == 0 or step == 1:
            print(f"step {step:5d}  loss {loss.item():.5f}  gen mean {gen.mean().item():.3f} std {gen.std().item():.3f}  {time.time()-t0:5.0f}s", flush=True)
        if step % 500 == 0 or step == a.steps:
            model.eval()
            with torch.no_grad():
                img = generate_region(model.cpu(), a.seed, 0, 0, 512, 512)
            Image.fromarray(img).save(os.path.join(out, f"sample_{step:05d}.png"))
            model.to(a.device).train()
            torch.save({"cfg": model.cfg.to_dict(), "state": model.state_dict(), "texture": a.texture,
                        "seed": a.seed}, os.path.join(out, "model.pt"))


if __name__ == "__main__":
    main()
