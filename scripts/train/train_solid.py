"""Train a 3D solid texture from a material's 2D maps, with no 3D data.

    python scripts/train/train_solid.py --texture marble --steps 10000 --device gpu

The network gives a color and a height at every point of space.  Each step it
generates thin slabs at random places, takes the one-voxel slice in the middle
of each, and compares those slices with random crops of the material's real
color and height maps, using the same sliced Wasserstein losses as the 2D
training.  A slice needs only a slab of noise as thick as the network's halo,
so the slices can be large without generating a whole volume.

--axes picks which slice directions are trained.  A material that looks the
same from every side uses all three (xyz).  A material with a grain, such as
wood with its fibres along x, uses the two directions that contain the grain
(zy): there is no photo of the end grain, so slices across the grain are left
untrained.

--relief picks what the height channel learns.  "weathered" is the material's
photographed height map.  "fracture" is its simulated break from
scripts/train/make_fracture_maps.py, so that a cut face has the relief of a fresh
break; for wood this also trains the slices across the grain, on the
end-grain face that script builds.

Writes runs/<texture>_solid/model.pt (or runs/<texture>_split/ for fracture)
and sample_XXXXX.png: three slices that cross in the middle of a block (z, y
and x), color above height.
"""
import argparse, collections, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from texsynth.data import has_end_grain, load_color_and_break, load_color_and_height, load_exemplar, map_path
from texsynth.device import pick_device
from texsynth.loss import VGGSlicedLoss, fit_whiteners, multiscale_swd
from texsynth.normals import encode_normals, fit_normal_strength, normals_from_height
from texsynth.solid import SolidConfig, SolidGenerator, solid_input, solid_region_float

# Generated slices are cut down by a random 0..ALIGN-1 voxels before the loss, as train.py does in 2D, so that
# the loss's pooling grid (2, 4 and 8 px) never lines up with the noise lattice.  Lined up, it prints a weave.
ALIGN = 8

# How a slice normal to each axis is laid out as an image: (thin axis in the tensor, image rows, image columns).
# Tensors are (N, C, z, y, x).  The x slice keeps y as its rows, so a layered material stays layered.
LAYOUT = {"z": (2, "y", "x"), "y": (3, "z", "x"), "x": (4, "y", "z")}


def slice_plan(model, axis, bs, patch, rng):
    """Where a batch of `bs` slices sits: `patch` x `patch` voxels, one voxel thick, normal to `axis`.

    Each slice is at a random far-apart place.  In-plane origins are multiples of the stride so
    the noise boxes have one shape; the thin axis takes a random phase of the stride per batch, so
    slices at every phase are trained.  Returns (boxes, crop): the stage-0 noise boxes to hash as
    (x0, y0, z0, w, h, d), and the offset of the slice inside the network output along each axis."""
    want = {k: (0, patch) for k in "xyz"}
    phase = rng.randrange(model.stride)
    want[axis] = (phase, phase + 1)
    need = {k: model.in_range(*want[k]) for k in "xyz"}
    crop = {k: want[k][0] - model.out_range(*need[k])[0] for k in "xyz"}
    size = tuple(need[k][1] - need[k][0] for k in "xyz")
    boxes = [tuple(rng.randint(-2**36, 2**36) + need[k][0] for k in "xyz") + size for _ in range(bs)]
    return boxes, crop


def slice_noise(cfg, seed, boxes):
    """The network input for the boxes of one batch: (N, in_ch, d, h, w)."""
    return torch.stack([solid_input(cfg, seed, *box) for box in boxes])


def noise_stream(model, seed, axes, bs, patch, rng, workers=3, ahead=4):
    """Endless (axis, noise, crop) batches, cycling through `axes`, hashed ahead of use on threads.

    Hashing the noise is CPU work that would otherwise make the GPU wait.  The places are drawn
    here, in order, so the stream is the same however the threads are scheduled."""
    with ThreadPoolExecutor(workers) as pool:
        queue = collections.deque()
        while True:
            while len(queue) < ahead * len(axes):
                for axis in axes:
                    boxes, crop = slice_plan(model, axis, bs, patch, rng)
                    queue.append((axis, crop, pool.submit(slice_noise, model.cfg, seed, boxes)))
            axis, crop, job = queue.popleft()
            yield axis, job.result(), crop


def exemplar_crops(exemplar, bs, patch, rng):
    """Random wrap-around crops (the materials tile), taken on the exemplar's own device."""
    _, height, width = exemplar.shape
    span = torch.arange(patch, device=exemplar.device)
    crops = []
    for _ in range(bs):
        rows, cols = (rng.randrange(height) + span) % height, (rng.randrange(width) + span) % width
        crops.append(exemplar[:, rows][:, :, cols])
    return torch.stack(crops)


def normal_image(height, strength):
    """Heights (N, H, W) -> their normal maps as images (N, 3, H-2, W-2): what a light sees of the relief."""
    return encode_normals(normals_from_height(height, strength))


def take_slice(volume, axis, crop, patch):
    """The slice from the network output as images (N, C, patch, patch)."""
    size = {k: patch for k in "xyz"}
    size[axis] = 1
    box = volume[:, :, crop["z"]:crop["z"] + size["z"], crop["y"]:crop["y"] + size["y"],
                 crop["x"]:crop["x"] + size["x"]]
    image = box.squeeze(LAYOUT[axis][0])
    return image.transpose(2, 3) if axis == "x" else image       # (z, y) -> rows y, columns z


@torch.no_grad()
def sample_sheet(model, seed, size, device):
    """Three slices through the middle of a block, color above height, as uint8 (2 * size, 3 * size, 3)."""
    half = size // 2
    boxes = {"z": (0, 0, half, size, size, 1), "y": (0, half, 0, size, 1, size), "x": (half, 0, 0, 1, size, size)}
    columns = []
    for axis in "zyx":
        out = solid_region_float(model, seed, *boxes[axis], device=device)[None]      # (1, C, d, h, w)
        image = out.squeeze(LAYOUT[axis][0])[0]
        image = image.transpose(1, 2) if axis == "x" else image
        height = image[3:4].expand(3, -1, -1) if image.shape[0] >= 4 else torch.zeros_like(image[:3])
        columns.append(torch.cat([image[:3], height], 1))
    sheet = torch.cat(columns, 2).clamp(0, 1)
    return (sheet * 255.0 + 0.5).floor().to(torch.uint8).permute(1, 2, 0).numpy()


def main():
    ap = argparse.ArgumentParser(description="Train a 3D solid texture on slices, from a material's 2D maps.")
    ap.add_argument("--texture", default="marble")
    ap.add_argument("--axes", default="xyz", help="slice directions to train, any of x, y, z (wood along x: zy)")
    ap.add_argument("--relief", default="weathered", choices=["weathered", "fracture"],
                    help="what the height learns: the photographed height map, or the simulated break")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=4, help="slices per direction per step")
    ap.add_argument("--patch", type=int, default=128, help="slice size in voxels")
    ap.add_argument("--widths", type=int, nargs="+", default=None, help="channels per stage (default 96 64 48)")
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--white-eps", type=float, default=1e-2, help="patch whitening strength (0 = off)")
    ap.add_argument("--w-patch", type=float, default=0.5, help="weight of the patch loss on color + height")
    ap.add_argument("--w-vgg", type=float, default=1.0, help="weight of the VGG feature loss on the color")
    ap.add_argument("--w-normal", type=float, default=None,
                    help="weight of the VGG feature loss on the normal map of the height, which is what keeps "
                         "ridges and facets sharp (default: 1 for --relief fracture, 0 for weathered)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--device", default="auto",
                    help="auto (GPU if there is one), cpu, gpu, or a torch device name such as cuda:1")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    axes = [k for k in "zyx" if k in a.axes]
    if not axes or set(a.axes) - set("xyz"):
        raise SystemExit("--axes takes letters from x, y, z")
    device = pick_device(a.device)
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    if torch.device(device).type == "cuda":            # training speed only; generation uses use_exact_gpu_math()
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    out = a.out or os.path.join("runs", f"{a.texture}_{'split' if a.relief == 'fracture' else 'solid'}")
    os.makedirs(out, exist_ok=True)

    torch.manual_seed(0)
    # One exemplar per slice direction.  Only wood has a second one: the end of the board.
    # `strength` is how many voxels of depth a height value of 1 stands for, which sets the slopes.
    height_range = voxels_per_unit = None
    w_normal = a.w_normal if a.w_normal is not None else (1.0 if a.relief == "fracture" else 0.0)
    if a.relief == "fracture":
        exemplar, voxels_per_unit = load_color_and_break(a.texture)
        exemplars = {k: exemplar for k in axes}
        if "x" in axes and has_end_grain(a.texture):
            exemplars["x"] = load_color_and_break(a.texture, end_grain=True)[0]
        strength = voxels_per_unit
    else:
        exemplar, height_range = load_color_and_height(a.texture)
        exemplars = {k: exemplar for k in axes}
        strength = fit_normal_strength(exemplar[3], load_exemplar(map_path(a.texture, "nor"))) if w_normal > 0 else 0.0
    cfg = SolidConfig(widths=tuple(a.widths)) if a.widths else SolidConfig()
    model = SolidGenerator(cfg).to(device)
    vgg = VGGSlicedLoss().to(device) if a.w_vgg > 0 or w_normal > 0 else None
    whiteners = {}
    for k in axes:
        fitted = fit_whiteners(exemplars[k], eps=a.white_eps) if a.white_eps > 0 else None
        whiteners[k] = fitted and [(mean.to(device), matrix.to(device)) for mean, matrix in fitted]
        exemplars[k] = exemplars[k].to(device)
    crop_rng = random.Random(1)
    stream = noise_stream(model, a.seed, axes, a.batch, a.patch, random.Random(0))
    print(f"{a.texture}: relief {a.relief}  axes {''.join(axes)}  params {model.n_params():,}  receptive field {model.receptive_field()} "
          f"voxels  device {device}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.05)

    start = time.time()
    for step in range(1, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        log = {}
        for _ in axes:                   # one direction at a time keeps the memory of one slab batch
            axis, noise, crop = next(stream)
            top, left, side = crop_rng.randrange(ALIGN), crop_rng.randrange(ALIGN), a.patch - ALIGN
            gen = take_slice(model(noise.to(device)), axis, crop, a.patch)[..., top:top + side, left:left + side]
            ref = exemplar_crops(exemplars[axis], a.batch, side, crop_rng)
            l_patch = multiscale_swd(gen, ref, whiteners[axis])
            l_vgg = vgg(gen[:, :3], ref[:, :3]) if a.w_vgg > 0 else gen.new_zeros(())
            l_normal = (vgg(normal_image(gen[:, 3], strength), normal_image(ref[:, 3], strength))
                        if w_normal > 0 else gen.new_zeros(()))
            ((a.w_patch * l_patch + a.w_vgg * l_vgg + w_normal * l_normal) / len(axes)).backward()
            log[axis] = (l_patch.item(), l_vgg.item(), l_normal.item(), gen[:, 3].std().item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0 or step == 1:
            parts = "  ".join(f"{k}: patch {p:.4f} vgg {v:.4f} normal {n:.4f} h-std {s:.3f}"
                              for k, (p, v, n, s) in log.items())
            print(f"step {step:5d}  {parts}  {time.time() - start:5.0f}s", flush=True)
        if step % a.save_every == 0 or step == a.steps:
            Image.fromarray(sample_sheet(model, a.seed, 256, device)).save(os.path.join(out, f"sample_{step:05d}.png"))
            torch.save({"kind": "solid", "cfg": cfg.to_dict(), "state": model.state_dict(), "texture": a.texture,
                        "axes": "".join(axes), "seed": a.seed, "relief": a.relief,
                        "maps": ["diff", "frac" if a.relief == "fracture" else "disp"],
                        "height_range": height_range, "voxels_per_unit": voxels_per_unit,
                        "normal_strength": strength, "w_normal": w_normal,
                        "end_grain": a.relief == "fracture" and "x" in axes and has_end_grain(a.texture),
                        "step": step}, os.path.join(out, "model.pt"))
    stream.close()
    print(f"done in {time.time() - start:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
