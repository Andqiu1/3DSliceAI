"""Add a new texture to a trained shared model by fitting only its code (generator frozen).

    python scripts/fit_texture.py runs/shared/model.pt --texture trail --steps 1500
    python scripts/fit_texture.py models/shared_7tex/model.pt --image my_photo.png --name bark --steps 1000

--texture takes a material from assets/ (its <name>_diff.png); --image takes any picture (PNG, JPEG, ...).
A tileable, evenly lit, top-down picture of at least 512 px works best; the model was trained at the pixel
scale of the 1k assets, so shrink very large photos or the grain will come out too coarse.
Writes into the checkpoint's folder: fit_<name>.pt (same model plus the new code), fit_<name>.png (montage)
and code_<name>.json, the 64 numbers you can load into the live viewer on the project page
("Your own texture" > "Load a fitted code").  On an Apple GPU 600 steps take about five minutes.
"""
import argparse, json, os, sys, time, random
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from texsynth import checkpoint
from texsynth.data import load_exemplar, map_path
from texsynth.device import pick_device
from texsynth.loss import VGGSlicedLoss, multiscale_swd, fit_whiteners
from texsynth.region import generate_region
from train import noise_batch, exemplar_crop, random_align


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--texture", help="material name in assets/ (uses <name>_diff.png)")
    ap.add_argument("--image", help="any image file to fit instead of an asset")
    ap.add_argument("--name", help="name of the new texture (default: the texture name or the image file name)")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patch", type=int, default=192)
    ap.add_argument("--lr", type=float, default=2e-2)
    ap.add_argument("--w-patch", type=float, default=0.02)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="auto",
                    help="auto (GPU if there is one), cpu, gpu, or a torch device name such as cuda:1")
    a = ap.parse_args()
    if bool(a.texture) == bool(a.image):
        ap.error("give exactly one of --texture and --image")
    a.name = a.name or a.texture or os.path.splitext(os.path.basename(a.image))[0]
    a.name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in a.name)
    a.device = pick_device(a.device)
    torch.set_num_threads(a.threads)

    model, codes, seed = checkpoint.load(a.ckpt, a.device)
    for p in model.parameters():
        p.requires_grad_(False)                         # generator frozen: only the code is learned
    if a.image:
        with Image.open(a.image) as im:
            ex = torch.from_numpy(np.asarray(im.convert("RGB"), np.float32) / 255.0).permute(2, 0, 1).contiguous()
        if min(ex.shape[-2:]) < 256:
            raise SystemExit(f"{a.image} is {ex.shape[-1]}x{ex.shape[-2]}; use an image at least 256 px on each side")
    else:
        ex = load_exemplar(map_path(a.texture, "diff"))
    wh = fit_whiteners(ex)
    vgg = VGGSlicedLoss().to(a.device)
    rng = random.Random(0); torch.manual_seed(0)
    # start from the mean of the known codes: a neutral point inside the learned family
    code = torch.nn.Parameter(torch.stack(list(codes.values())).mean(0).clone().to(a.device))
    opt = torch.optim.Adam([code], lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.05)
    before = generate_region(model.cpu(), seed, 0, 0, 256, 256, code=code.detach().cpu())
    model.to(a.device)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        z, c = noise_batch(model, seed, a.batch, a.patch, rng, a.device)
        gen = model(z, code[None].repeat(a.batch, 1))[..., c:c + a.patch, c:c + a.patch]
        gen = random_align(gen, rng)
        ref = torch.stack([exemplar_crop(ex, gen.shape[-1], rng) for _ in range(a.batch)]).to(a.device)
        l_vgg = vgg(gen, ref)
        l_patch = sum(multiscale_swd(gen[k:k + 1], ref[k:k + 1], wh) for k in range(a.batch)) / a.batch
        loss = l_vgg + a.w_patch * l_patch
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step % 100 == 0 or step == 1:
            print(f"step {step:5d}  loss {loss.item():.4f} (vgg {l_vgg.item():.4f} patch {l_patch.item():.4f})  {time.time()-t0:5.0f}s", flush=True)
    out_dir = os.path.dirname(a.ckpt)
    ck = torch.load(a.ckpt, map_location="cpu")
    extra = dict(ck.get("extra_codes", {})); extra[a.name] = code.detach().cpu()
    checkpoint.save(os.path.join(out_dir, f"fit_{a.name}.pt"), model.cpu(), ck["names"], seed, extra)
    after = generate_region(model, seed, 0, 0, 256, 256, code=code.detach().cpu())
    e = (ex[:, :256, :256].permute(1, 2, 0) * 255).round().byte().numpy()
    m = Image.new("RGB", (768, 256))
    for i, im in enumerate((e, before, after)):
        m.paste(Image.fromarray(im), (256 * i, 0))
    m.save(os.path.join(out_dir, f"fit_{a.name}.png"))
    cpath = os.path.join(out_dir, f"code_{a.name}.json")
    with open(cpath, "w") as f:
        json.dump({"format": "tex-synth-code", "version": 1, "name": a.name, "embedDim": int(code.numel()),
                   "modelParams": int(sum(p.numel() for p in model.parameters())),
                   "code": [round(float(v), 6) for v in code.detach().cpu()]}, f)
    print(f"saved; montage = exemplar | start code | fitted code; code file: {cpath}")


if __name__ == "__main__":
    main()
