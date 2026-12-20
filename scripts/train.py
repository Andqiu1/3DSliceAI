"""Train one shared model on several textures (diffuse), one learned code per texture.

    python scripts/train.py --textures soil,pine,dark_rock,marble,osb,desert_sand,carved_layer_stack
A single texture works too (--textures soil).  Needs the VGG weights: python scripts/fetch_vgg.py
"""
import argparse, os, sys, time, random
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from texsynth import checkpoint
from texsynth.data import load_exemplar, map_path
from texsynth.device import pick_device
from texsynth.loss import VGGSlicedLoss, multiscale_swd, fit_whiteners, spectrum_loss
from texsynth.model import Generator, GenConfig
from texsynth.noise import build_input
from texsynth.region import generate_region


def noise_batch(model, seed, bs, patch, rng, device):
    """Input windows for `bs` output patches of size `patch` at random far-apart positions.

    Patch origins are multiples of the stride so every window has the same shape; the network is a
    fixed function of absolute coordinates, so this loses nothing.
    Returns (input, crop) where crop = offset of the patch inside the network output."""
    S = model.stride
    ax0, ax1 = model.in_range(0, patch)
    ay0, ay1 = model.in_range(0, patch)
    ox0, _ = model.out_range(ax0, ax1)
    zs = []
    for _ in range(bs):
        px, py = S * rng.randint(-2**38, 2**38), S * rng.randint(-2**38, 2**38)
        zs.append(build_input(model.cfg.noise_ch, model.cfg.coarse, seed, px // S + ax0, py // S + ay0,
                              ax1 - ax0, ay1 - ay0))
    return torch.stack(zs).to(device), -ox0


ALIGN = 8      # >= VGG's deepest pooling stride, so the pooling grid never lines up with the lattice


def random_align(gen, rng):
    """Crop a random 0..7 px offset (and ALIGN px of size) off a generated patch, so VGG's pooling
    grid is not locked to the generator's lattice phase.  Returns the cropped patch."""
    oy, ox = rng.randrange(ALIGN), rng.randrange(ALIGN)
    n = gen.shape[-1] - ALIGN
    return gen[..., oy:oy + n, ox:ox + n]


def exemplar_crop(ex, patch, rng, isotropic=False):
    """Random wrap-around crop (the Poly Haven materials tile).  For textures with no preferred
    direction (`isotropic`), also a random 90-degree rotation and flip: the 3x3 grid of the network
    otherwise prefers horizontal/vertical strokes, and training on all 8 orientations of the
    exemplar removes that preference without changing what the texture is."""
    _, H, W = ex.shape
    dy, dx = rng.randrange(H), rng.randrange(W)
    c = torch.roll(ex, (-dy, -dx), (1, 2))[:, :patch, :patch]
    if isotropic:
        c = torch.rot90(c, rng.randrange(4), (1, 2))
        if rng.random() < 0.5:
            c = c.flip(2)
    return c


def montage(model, codes, names, exemplars, seed):
    """Row 1: generated 256 px per texture; row 2: exemplar crops."""
    top = [Image.fromarray(generate_region(model.cpu(), seed, 0, 0, 256, 256, code=codes[n])) for n in names]
    W = 256 * len(names)
    m = Image.new("RGB", (W, 512))
    for i, n in enumerate(names):
        m.paste(top[i], (256 * i, 0))
        e = (exemplars[n][:, :256, :256].permute(1, 2, 0) * 255).round().byte().numpy()
        m.paste(Image.fromarray(e), (256 * i, 256))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--textures", default="soil", help="comma-separated material names")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patch", type=int, default=192)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--w-vgg", type=float, default=1.0, help="weight of the VGG-feature SW loss")
    ap.add_argument("--w-patch", type=float, default=0.02, help="weight of the pixel-patch SW loss (keeps colours)")
    ap.add_argument("--w-spec", type=float, default=0.02, help="weight of the power-spectrum loss (kills lattice-frequency spikes)")
    ap.add_argument("--isotropic", default="soil,dark_rock,marble,osb",
                    help="textures with no preferred direction: exemplar crops are randomly rotated/flipped "
                         "(pine, desert_sand and carved_layer_stack have direction, so they are left alone)")
    ap.add_argument("--white-eps", type=float, default=1e-2, help="patch whitening strength (0 = off)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--threads", type=int, default=2, help="CPU threads (noise hashing, data prep); the GPU does the rest")
    ap.add_argument("--device", default="auto",
                    help="auto (GPU if there is one), cpu, gpu, or a torch device name such as cuda:1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/state.pt (saved every 500 steps)")
    a = ap.parse_args()
    iso = set(a.isotropic.split(",")) if a.isotropic else set()
    a.device = pick_device(a.device)
    if a.device.startswith("cuda"):                 # training does not need exact math (generation does)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    torch.set_num_threads(a.threads)
    try:
        torch.set_num_interop_threads(a.threads)
    except RuntimeError:
        pass
    names = a.textures.split(",")
    out = a.out or os.path.join("runs", "shared" if len(names) > 1 else names[0])
    os.makedirs(out, exist_ok=True)

    torch.manual_seed(0); rng = random.Random(0)
    exemplars = {n: load_exemplar(map_path(n, "diff")) for n in names}
    wh = {n: fit_whiteners(exemplars[n], eps=a.white_eps) for n in names} if a.white_eps > 0 else None
    model = Generator(GenConfig(n_textures=len(names))).to(a.device)
    vgg = VGGSlicedLoss().to(a.device)
    print(f"textures {names}\nparams {model.n_params():,}  receptive field ~{model.receptive_field()} px  device {a.device}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.05)
    start = 0
    state_path = os.path.join(out, "state.pt")
    if a.resume and os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu")
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start = st["step"]
        print(f"resumed from step {start}", flush=True)
    t0 = time.time()
    for step in range(start + 1, a.steps + 1):
        rng.seed(a.seed * 1_000_003 + step)            # reproducible per step, so resuming is seamless
        if step % 20 == 0 and a.device == "mps":
            torch.mps.empty_cache()                    # the MPS backend slowly accumulates sort buffers
        idx = [rng.randrange(len(names)) for _ in range(a.batch)]
        z, c = noise_batch(model, a.seed, a.batch, a.patch, rng, a.device)
        gen = model(z, model.texture_code(idx))[..., c:c + a.patch, c:c + a.patch]
        gen = random_align(gen, rng)
        ref = torch.stack([exemplar_crop(exemplars[names[i]], gen.shape[-1], rng, names[i] in iso) for i in idx]).to(a.device)
        l_vgg = vgg(gen, ref)
        l_patch = sum(multiscale_swd(gen[k:k + 1], ref[k:k + 1], wh[names[i]] if wh else None)
                      for k, i in enumerate(idx)) / a.batch
        l_spec = spectrum_loss(gen, ref)
        loss = a.w_vgg * l_vgg + a.w_patch * l_patch + a.w_spec * l_spec
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % 100 == 0 or step == 1:
            print(f"step {step:5d}  loss {loss.item():.4f} (vgg {l_vgg.item():.4f} patch {l_patch.item():.4f} spec {l_spec.item():.3f})  "
                  f"gen mean {gen.mean().item():.3f} std {gen.std().item():.3f}  {time.time()-t0:5.0f}s"
                  + (f"  gpu {torch.mps.driver_allocated_memory()/2**30:.1f}GiB" if a.device == "mps" else ""), flush=True)
        if step % 500 == 0 or step == a.steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step}, state_path)
        if step % 1000 == 0 or step == a.steps:
            model.eval()
            with torch.no_grad():
                codes = {n: model.texture_code(i).detach().cpu() for i, n in enumerate(names)}
                montage(model, codes, names, exemplars, a.seed).save(os.path.join(out, f"samples_{step:05d}.png"))
            model.to(a.device).train()
            checkpoint.save(os.path.join(out, "model.pt"), model.cpu(), names, a.seed)
            model.to(a.device)


if __name__ == "__main__":
    main()
