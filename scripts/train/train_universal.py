"""Train ONE generator plus an exemplar encoder on many textures, so any new texture can be encoded in a
single step (and then optionally refined: scripts/render/render_maps.py --exemplar --normal --fit-steps N;
scripts/train/fit_code.py measures what refining gains).

    python scripts/train/train_universal.py --data assets/polyhaven --steps 30000 --out runs/universal

Every step: pick textures; for each, one exemplar crop A (the target) and another crop B of the same
texture (what the encoder sees).  code = encoder(B); the generator, given noise and that code, must
produce something whose statistics match A.  The same random rotation/flip and colour change is applied
to A and B, so the code also carries orientation and colour, and every texture appears in many variants.
Held-out textures (never trained on) are listed in <out>/holdout.json and encoded in the sample montages.
With --height the generator also outputs height (channel 3), trained from each texture's <name>_disp.png (stretched
to its 1-99 % range); the encoder still sees colour only, so a new texture needs just a photo.  Normals are not
trained: texsynth.maps computes them from the generated height.
"""
import argparse, glob, json, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from texsynth import checkpoint
from texsynth.data import map_path
from texsynth.device import pick_device
from texsynth.encoder import ExemplarEncoder
from texsynth.loss import (blotch_loss, piece_color_loss, piece_color_stats, piece_shape_loss, piece_shape_stats, line_loss, VGGSlicedLoss, fit_whiteners, multiscale_swd, spectrum_loss, patchiness_loss, color_stats_loss, coarse_color_loss, autocorr_loss,
                           color_height_loss, slope_loss)
from texsynth.model import Generator, GenConfig, composite
from texsynth.noise import joint_distance, param_lattice_field, transform_params
from texsynth.pitch import lattice_params
from texsynth.flow import measure_flow, transform_flow
from texsynth.adversarial import MultiScaleDisc, d_loss, g_loss
from texsynth.region import generate_region
from texsynth.maps import load_height
from texsynth.data import stretch_to_unit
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
    """Wrap-around crop (the materials tile), uint8 -> float [0, 1] (a float exemplar is taken as it is)."""
    c = torch.roll(ex_u8, (-dy, -dx), (1, 2))[:, :size, :size]
    return c.float() / 255.0 if c.dtype == torch.uint8 else c.float()


def crop_scaled(ex_u8, size, s, rng):
    """A size x size crop of the exemplar shown at scale s (s = 2: everything twice as big, so the source crop is
    half as wide and is enlarged), as float [0, 1].  s = 1 is a plain crop."""
    _, H, W = ex_u8.shape
    src = min(H, W, max(8, int(round(size / s))))
    x = crop(ex_u8, src, rng.randrange(H), rng.randrange(W))
    if src != size:
        x = F.interpolate(x[None], size=(size, size), mode="bilinear", align_corners=False, antialias=src > size)[0]
    return x


class Aug:
    """One random orientation + colour change, applied identically to the target crop and the encoder crop."""
    def __init__(self, rng, color=0.3, turn=True):
        self.k = rng.randrange(4); self.flip = rng.random() < 0.5
        if not turn:
            self.k, self.flip = 0, False
        self.M = hue_matrix(rng.uniform(0, 2 * np.pi)) if rng.random() < color else None
        self.gain = rng.uniform(0.8, 1.2) if self.M is not None else 1.0

    def __call__(self, x):
        """x: (3, H, W) colour, or (4, H, W) colour + height (the colour change leaves height alone)."""
        x = torch.rot90(x, self.k, (1, 2))
        if self.flip:
            x = x.flip(2)
        if self.M is not None:
            rgb = (torch.einsum("ij,jhw->ihw", self.M, x[:3]) * self.gain).clamp(0, 1)
            x = torch.cat([rgb, x[3:]], dim=0)
        return x


def montage(model, enc, exemplars, names, seed, device, size=256, labels=None, heights=None, flows=None):
    """Row 1: generated from the encoded exemplar; row 2: exemplar crop.  With height, rows 3 and 4 are the
    generated and the exemplar height."""
    rows = 4 if model.cfg.out_ch > 3 else 2
    m = Image.new("RGB", (size * len(names), rows * size))
    for i, n in enumerate(names):
        img = exemplars[n].float() / 255.0
        code = enc.encode(img)
        g = generate_region(model, seed, 0, 0, size, size, device=device, code=code,
                            lattice_params=labels[n] if labels else None, flow_params=flows[n] if flows else None)
        m.paste(Image.fromarray(g[..., :3]), (size * i, 0))
        e = (img[:, :size, :size].permute(1, 2, 0) * 255).round().byte().numpy()
        m.paste(Image.fromarray(e), (size * i, size))
        if rows == 4:
            m.paste(Image.fromarray(g[..., 3]).convert("RGB"), (size * i, 2 * size))
            if heights is not None and n in heights:
                hh = (heights[n][0, :size, :size].float() * 255).round().byte().numpy()
                m.paste(Image.fromarray(hh).convert("RGB"), (size * i, 3 * size))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="assets/polyhaven", help="folder of <name>_diff.png training textures")
    ap.add_argument("--originals", default=ORIGINALS, help="assets/materials/<name>_diff.png textures to add ('' for none)")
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
    ap.add_argument("--w-piece-color", type=float, default=0.0, help="weight of the colour piece by piece "
                    "(loss.piece_color_loss): colour spread inside a brick or tile, and the colours of whole pieces per "
                    "piece type, against the photo's own pieces (the lattice laid over the photo, layout_detect.place_lattice)")
    ap.add_argument("--w-piece-shape", type=float, default=0.0, help="weight of loss.piece_shape_loss: joints as "
                    "sharp as the photo's (colour and gradient against the distance from a joint) and the insides of pieces "
                    "as smooth (no lumps), against the photo's own pieces; needs --w-piece-color")
    ap.add_argument("--w-line", type=float, default=0.0, help="weight of loss.line_loss: thin dark lines (cracks, "
                    "joints) as thin and dark as the photo's, and no light lumps it lacks")
    ap.add_argument("--cells-only", default="", help="with --cells: the textures that get the stone cells (the rest get "
                    "them at zero, through element 6 of their flow params)")
    ap.add_argument("--w-coarse-color", type=float, default=0.0, help="weight of the colour spread at the size of a brick "
                    "(loss.coarse_color_loss: colours averaged over 8, 16 and 32 px), so bricks keep their different colours")
    ap.add_argument("--w-zoom", type=float, default=0.0,
                    help="weight of a VGG loss on enlarged crops (--zoom-factor), so thin cracks and lines count more")
    ap.add_argument("--zoom-factor", type=int, default=2, help="enlargement of the --w-zoom crops (crop side 1/factor)")
    ap.add_argument("--w-patch", type=float, default=0.0,
                    help="weight of the whitened pixel-patch loss of train.py (fine detail: thin cracks, sharp edges)")
    ap.add_argument("--w-spec", type=float, default=0.02)
    ap.add_argument("--w-patchy", type=float, default=0.3)
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation: each step averages the gradients of this many "
                    "batches of --batch (effective batch = accum x batch, at the memory of one)")
    ap.add_argument("--w-ac", type=float, default=0.0, help="weight of the autocorrelation loss (structure size)")
    ap.add_argument("--ac-lag", type=int, default=96, help="largest lag (px) the autocorrelation loss looks at")
    ap.add_argument("--enc-ac", type=int, default=0, help="autocorrelation lags the encoder reads (0 = VGG statistics only)")
    ap.add_argument("--layout-ch", type=int, default=0, help="channels of the layout network's output (0 = no layout network)")
    ap.add_argument("--layout-width", type=int, default=64)
    ap.add_argument("--lattice", action="store_true", help="add the brick / plank / tile lattice input channels")
    ap.add_argument("--plattice", action="store_true",
                    help="add the parametric lattice: pitch, bond and strength estimated from each exemplar (texsynth.pitch)")
    ap.add_argument("--plattice-stages", action="store_true",
                    help="with --plattice, also feed the lattice to every later stage at full resolution (2 px, then 1 px)")
    ap.add_argument("--reschedule", action="store_true",
                    help="with --resume: anneal the learning rate to --steps from the resumed step (to shorten or lengthen a run)")
    ap.add_argument("--height", action="store_true", help="also generate height, from <name>_disp.png")
    ap.add_argument("--w-height", type=float, default=1.0, help="weight of the height and colour+height VGG losses")
    ap.add_argument("--w-hcorr", type=float, default=1.0, help="weight of the colour-height correlation loss")
    ap.add_argument("--w-hjoint", type=float, default=1.0,
                    help="weight of the joint colour+height VGG term inside the height loss (it ties colour to height)")
    ap.add_argument("--w-slope", type=float, default=0.5, help="weight of the height slope loss (normal steepness)")
    ap.add_argument("--noise-stages", type=int, default=0,
                    help="channels of white noise fed to every later stage at its own resolution (fine dots, grains)")
    ap.add_argument("--rescale", type=float, default=0.0,
                    help="F > 1: show textures at a random scale between 1/F and F (log-uniform), lattice pitches scaled to match")
    ap.add_argument("--rescale-p", type=float, default=0.8, help="probability that a sample is rescaled")
    ap.add_argument("--color-aug", type=float, default=0.3, help="probability of a random hue rotation / gain")
    ap.add_argument("--rotate", default="all", help="textures given random 90 degree turns and flips: all, none, "
                    "or comma-separated names (train.py turns only the isotropic ones)")
    ap.add_argument("--focus", default="", help="training textures to draw more often (comma-separated names)")
    ap.add_argument("--focus-frac", type=float, default=0.5, help="share of each batch drawn from --focus")
    ap.add_argument("--own-codes", action="store_true", help="give each training texture its own learned offset, "
                    "added to the code the encoder makes from its photo (zero at first, so a resumed run starts unchanged); "
                    "held-out textures and new photos keep the encoder's code alone")
    ap.add_argument("--own-codes-lr", type=float, default=0.0, help="learning rate of those offsets (0 = 10 x --lr), "
                    "following the main schedule")
    ap.add_argument("--lattice-layouts", default="", help="JSON file {texture: [px, py, bond, vert, sx, sy, layout]} of "
                    "hand-set parametric lattices (herringbone, basketweave, 45-degree grids) that replace the measured ones")
    ap.add_argument("--no-lattice", default="", help="textures whose measured lattice is false: train them with none "
                    "(the label is stored in model.pt, so --texture renders use it)")
    ap.add_argument("--flow-dir", action="store_true", help="stretch the coarse noise along each texture's measured "
                    "direction (texsynth.flow.measure_flow)")
    ap.add_argument("--flow", action="store_true", help="add the smooth line and contour-band inputs (texsynth.flow), "
                    "switched on per texture by --flow-lines and --flow-bands")
    ap.add_argument("--flow-lines", default="", help="textures that get the line inputs (cracks, veins)")
    ap.add_argument("--flow-bands", default="", help="textures that get the contour-band inputs (layers, rings)")
    ap.add_argument("--no-fine", default="", help="textures without the per-stage white noise (smooth, polished "
                    "surfaces); stored with the model as each texture's flow params, also without --flow-dir or --flow")
    ap.add_argument("--no-dir", default="", help="textures whose measured direction is false: no stretch")
    ap.add_argument("--w-adv", type=float, default=0.0, help="weight of the detector loss: patch discriminators at full, "
                    "1/2 and 1/4 size that also see the texture code (texsynth.adversarial)")
    ap.add_argument("--adv-lr", type=float, default=2e-4)
    ap.add_argument("--adv-r1", type=float, default=1.0, help="R1 gradient penalty weight on the photo crops")
    ap.add_argument("--adv-start", type=int, default=200, help="steps the discriminator trains before the generator feels it")
    ap.add_argument("--height-scale", default="stretch", choices=["stretch", "real"],
                    help="stretch: each height map's 1-99%% band fills 0..1 (pine's flat board becomes 117x deeper); "
                    "real: centred at 0.5 with its stored range kept (times --height-gain), so flat textures stay flat")
    ap.add_argument("--height-gain", type=float, default=1.0, help="with --height-scale real: one gain for every texture")
    ap.add_argument("--couple-min-relief", type=float, default=0.0,
                    help="apply the colour-height terms (joint VGG, correlation) only to textures whose height 1-99%% band "
                    "(as trained) is at least this; flat textures then get no relief painted into their colour")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--prefetch", type=int, default=3, help="steps of noise/crops prepared ahead in background threads")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--w-blotch", type=float, default=0.0, help="weight of loss.blotch_loss: windows of the colour far "
                    "busier than the photo's busiest (dark marks, white flecks, smudges) cost, one-sided")
    ap.add_argument("--joint-mask", action="store_true", help="draw pieces and joints as two layers put together by the "
                    "lattice's joint distance (GenConfig.joint_mask); with --init-from a model without it, both layers start "
                    "as its output")
    ap.add_argument("--cells", default="", help="stone-cell sizes in px, e.g. 16,32,64,128 (texsynth.noise.cell_field)")
    ap.add_argument("--streaks", action="store_true", help="streak channels at the later stages (noise.streak_field)")
    ap.add_argument("--init-from", default="", help="start from this model.pt (generator and encoder); new input "
                                                   "channels (--cells, --streaks) start with zero weights")
    ap.add_argument("--init-new-scale", type=float, default=0.0,
                    help="with --init-from: start the new inputs' weights random, this fraction of the old inputs' size")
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
        held = sorted(random.Random(99).sample(paths, min(a.holdout, len(paths)))) if a.holdout else []
    keep = set(a.names.split(",")) if a.names else set(byname)
    tex = {n: p for n, p in byname.items() if p not in held and n in keep}
    for n in filter(None, a.originals.split(",")):
        tex[n] = map_path(n, "diff")
    hold = {os.path.basename(p)[:-9]: p for p in held}
    if a.height:                              # only textures with a height map
        has = lambda p: os.path.exists(str(p)[:-9] + "_disp.png")
        drop = [n for n, p in {**tex, **hold}.items() if not has(p)]
        tex = {n: p for n, p in tex.items() if has(p)}; hold = {n: p for n, p in hold.items() if has(p)}
        if drop:
            print(f"no height map, left out: {drop}", flush=True)
    json.dump({"holdout": sorted(hold), "train": sorted(tex)}, open(os.path.join(a.out, "holdout.json"), "w"), indent=1)
    exemplars = {n: load_u8(p) for n, p in tex.items()}
    hold_ex = {n: load_u8(p) for n, p in hold.items()}
    heights, stacks = {}, {}
    if a.height:
        for n, p in {**tex, **hold}.items():
            raw = torch.from_numpy(load_height(str(p)[:-9] + "_disp.png"))
            if a.height_scale == "real":
                heights[n] = (0.5 + (raw - raw.median()) * a.height_gain).clamp(0, 1)[None]
            else:
                heights[n] = stretch_to_unit(raw)[0][None]
        relief = {n: float(torch.quantile(h.flatten()[::7].float(), 0.99) - torch.quantile(h.flatten()[::7].float(), 0.01)) for n, h in heights.items()}
        print("height 1-99% band as trained: " + ", ".join(f"{n} {relief[n]:.3f}" for n in sorted(relief) if n in tex or n in hold)[:2000], flush=True)
        # colour + height in one float16 tensor per texture, so one crop gives an aligned pair
        stacks = {n: torch.cat([exemplars[n].float() / 255.0, heights[n]]).half() for n in exemplars}
    # per-texture patch whitening, fitted on the colour photo as in train.py (weights fine detail over colour)
    whiten = {n: fit_whiteners(x.float() / 255.0, eps=1e-2) for n, x in exemplars.items()} if a.w_patch else {}
    names = sorted(exemplars)
    print(f"{len(names)} training textures, {len(hold_ex)} held out, device {a.device}", flush=True)

    assert not (a.lattice and a.plattice), "--lattice and --plattice are alternatives"
    assert not (a.plattice and a.layout_ch), "no parametric lattice with a layout network in this script"
    labels = {}
    if a.plattice:
        for n, x in {**exemplars, **hold_ex}.items():
            labels[n] = lattice_params(x.permute(1, 2, 0).numpy().astype(np.float64) / 255.0)
        if a.lattice_layouts:
            for n, v in json.load(open(a.lattice_layouts)).items():
                if n in labels:
                    labels[n] = tuple(v)
                    print(f"lattice of {n} set by hand: {tuple(v)}", flush=True)
        for n in (v for v in a.no_lattice.split(",") if v):
            labels[n] = (0.0, 0.0, 0.0, 0, 0.0, 0.0)
        json.dump(labels, open(os.path.join(a.out, "lattice_labels.json"), "w"), indent=1)
        tr = [labels[n] for n in names]
        print(f"lattice labels: {sum(1 for p in tr if p[4] and p[5])} textures with both axes, "
              f"{sum(1 for p in tr if bool(p[4]) != bool(p[5]))} with one, {sum(1 for p in tr if not (p[4] or p[5]))} with none; "
              f"{sum(1 for p in tr if p[2] > 0)} with a bond", flush=True)
    flows = {}
    if a.flow or a.flow_dir or a.no_fine or a.cells_only:
        lines, bands, nodir, nofine = (set(v for v in t.split(",") if v) for t in (a.flow_lines, a.flow_bands, a.no_dir, a.no_fine))
        for n, x in {**exemplars, **hold_ex}.items():
            th, r = (0.0, 1.0) if (n in nodir or not a.flow_dir) else measure_flow(x.permute(1, 2, 0).numpy().astype(np.float64) / 255.0)
            flows[n] = (th, r, int(a.flow and n in lines), int(a.flow and n in bands), 1.0) + ((0.0,) if n in nofine else ())
            if a.cells_only:
                cellset = set(v for v in a.cells_only.split(",") if v)
                flows[n] = flows[n][:5] + ((0.0 if n in nofine else 1.0), (1.0 if n in cellset else 0.0))
        json.dump(flows, open(os.path.join(a.out, "flow_params.json"), "w"), indent=1)
        print("flow params: " + ", ".join(f"{n} {np.degrees(f[0]):.0f}deg r{f[1]:.1f}" + (" lines" if f[2] else "") + (" bands" if f[3] else "") + (" no-fine" if len(f) > 5 and f[5] == 0 else "") + (" cells" if len(f) > 6 and f[6] else "")
                                          for n, f in flows.items() if f[1] > 1 or f[2] or f[3] or (len(f) > 5 and f[5] == 0) or (len(f) > 6 and f[6])), flush=True)
    pieces = {}                                # photo piece colours per lattice texture, for --w-piece-color
    if a.w_piece_color and labels:
        from texsynth.layout_detect import place_lattice, piece_typed
        for n in names:
            p = labels[n]
            if not (p[0] or p[1]) or not (p[4] or p[5]):
                continue
            x = exemplars[n].float() / 255.0
            f = place_lattice(x.permute(1, 2, 0).numpy().astype(np.float64), p, a.seed)
            means, within, typed = piece_color_stats(x, f, typed=piece_typed(p))
            if sum(v.shape[0] for v in means.values()) >= 4:
                pieces[n] = (means, within, typed, piece_shape_stats(x, f) if a.w_piece_shape else None)
        print(f"piece colours from the photo for {len(pieces)} textures: " + ", ".join(
            f"{n} {sum(v.shape[0] for v in m.values())} pieces{' typed' if t else ''} within {w:.3f}" for n, (m, w, t, _) in sorted(pieces.items()))[:3000], flush=True)
    cfg = GenConfig(n_textures=1, out_ch=4 if a.height else 3, coarse=tuple(tuple(int(v) for v in c.split(":")) for c in a.coarse.split(",")),
                    widths=tuple(int(w) for w in a.widths.split(",")), lattice=a.lattice, plattice=a.plattice, plattice_stages=a.plattice_stages, noise_stages=a.noise_stages,
                    layout_ch=a.layout_ch, layout_width=a.layout_width,
                    cells=tuple(int(v) for v in a.cells.split(",")) if a.cells else (), streaks=a.streaks,
                    flow=a.flow, flow_dir=a.flow_dir, joint_mask=a.joint_mask)
    assert not a.joint_mask or (a.plattice and not a.layout_ch), "--joint-mask needs --plattice and no layout network"
    torch.manual_seed(0); rng = random.Random(0)
    model = Generator(cfg).to(a.device)
    vgg = VGGSlicedLoss().to(a.device)
    enc = ExemplarEncoder(cfg.embed_dim, ac_lags=a.enc_ac, crop=a.enc_crop).attach(vgg).to(a.device)
    assert not a.enc_ac or a.enc_crop >= 2 * a.enc_ac + 2, "--enc-crop must be at least 2 * --enc-ac + 2"
    if a.init_from and not (a.resume and os.path.exists(os.path.join(a.out, "state.pt"))):
        ck0 = torch.load(a.init_from, map_location="cpu")
        if a.joint_mask and ck0["state"]["out.weight"].shape[0] == cfg.out_ch:
            # both layers start as the old output and the joint half-width at 2 px, so the model computes exactly
            # what the old one did until training pulls the layers apart
            w0, b0 = ck0["state"]["out.weight"], ck0["state"]["out.bias"]
            ck0["state"]["out.weight"] = torch.cat([w0, w0, torch.zeros_like(w0[:1])], 0)
            ck0["state"]["out.bias"] = torch.cat([b0, b0, torch.full_like(b0[:1], float(np.log(3 / 4)))], 0)
            print("joint mask: pieces and joints layers both start as the old output", flush=True)
        grown = checkpoint.expand_state(ck0["state"], model, new_scale=a.init_new_scale)
        enc.load_state_dict(ck0["encoder"]["state"])
        model.to(a.device); enc.to(a.device)
        print(f"started from {a.init_from}; new input channels with zero weights in {', '.join(grown) or 'none'}", flush=True)
    params = list(model.parameters()) + enc.parameters_()
    own = opt_own = None
    oi = {n: i for i, n in enumerate(names)}
    if a.own_codes:                            # per-texture offsets on the encoder's code (`checkpoint.save` own_codes)
        own = torch.zeros(len(names), cfg.embed_dim)
        if a.init_from and not (a.resume and os.path.exists(os.path.join(a.out, "state.pt"))):
            for n, v in torch.load(a.init_from, map_location="cpu").get("own_codes", {}).items():
                if n in oi:
                    own[oi[n]] = v
        own = torch.nn.Parameter(own.to(a.device))
        own_lr = a.own_codes_lr or 10 * a.lr
        opt_own = torch.optim.Adam([own], lr=own_lr)
    print(f"generator {model.n_params():,} params, receptive field ~{model.receptive_field()} px; "
          f"encoder {sum(p.numel() for p in enc.parameters_()):,} params, {cfg.in_ch} input channels", flush=True)
    opt = torch.optim.Adam(params, lr=a.lr)
    disc = opt_d = None
    if a.w_adv:
        torch.manual_seed(1)
        disc = MultiScaleDisc(cfg.out_ch, cfg.embed_dim).to(a.device)
        opt_d = torch.optim.Adam(disc.parameters(), lr=a.adv_lr, betas=(0.0, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.05)
    state_path = os.path.join(a.out, "state.pt")
    start = 0
    if a.resume and os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu")
        model.load_state_dict(st["model"]); enc.load_state_dict(st["enc"])
        if disc is not None and "disc" in st:
            disc.load_state_dict(st["disc"]); opt_d.load_state_dict(st["opt_d"])
        opt.load_state_dict(st["opt"]); start = st["step"]
        if own is not None and "own" in st:
            st_own = st["own"]
            with torch.no_grad():
                for n, v in st_own.items():
                    if n in oi:
                        own[oi[n]] = v.to(a.device)
            if "opt_own" in st:
                opt_own.load_state_dict(st["opt_own"])
        elif own is not None:
            print("own codes: none in the saved state, starting them at zero", flush=True)
        if a.reschedule:                      # cosine from the current step to the new --steps, in closed form
            eta = 0.05
            f = lambda t: eta + (1 - eta) * 0.5 * (1 + np.cos(np.pi * min(t, a.steps) / a.steps))
            for g in opt.param_groups:
                g["initial_lr"] = a.lr
            sched = torch.optim.lr_scheduler.LambdaLR(opt, f)
            sched.last_epoch = start
            for g in opt.param_groups:
                g["lr"] = a.lr * f(start)
        else:
            sched.load_state_dict(st["sched"])
        print(f"resumed from step {start}" + (f", learning rate {opt.param_groups[0]['lr']:.2e} annealed to step {a.steps}"
                                              if a.reschedule else ""), flush=True)

    def save_model():
        enc.eval(); model.eval()
        with torch.no_grad():
            codes = {n: enc.encode(x.float() / 255.0).cpu() for n, x in {**exemplars, **hold_ex}.items()}
            own_codes = {n: own[oi[n]].detach().cpu() for n in names} if own is not None else None
            for n, v in (own_codes or {}).items():
                codes[n] = codes[n] + v                # the code a training texture is drawn with
        checkpoint.save(os.path.join(a.out, "model.pt"), model.cpu(), ["_none"], a.seed, codes, enc,
                        lattice_params=labels or None, flow_params=flows or None, own_codes=own_codes)
        model.to(a.device).train(); enc.train()

    t0 = time.time()
    n_out = a.patch - ALIGN
    focus = [n for n in a.focus.split(",") if n]
    assert all(n in names for n in focus), f"--focus names not in training: {[n for n in focus if n not in names]}"

    def make_batch(step):
        """Everything for one step that needs no GPU (noise, lattice, crops, augmentation), as a pure function
        of the step, so a few steps can be prepared in background threads while the GPU works."""
        r = random.Random(a.seed * 1_000_003 + step)
        # with --focus, a share of the batch comes from those textures (the random stream is unchanged without it)
        idx = [focus[r.randrange(len(focus))] if focus and r.random() < a.focus_frac else names[r.randrange(len(names))]
               for _ in range(a.batch)]
        augs = [Aug(r, a.color_aug, a.rotate == "all" or n in a.rotate.split(",")) for n in idx]
        scales = [float(np.exp(r.uniform(-np.log(a.rescale), np.log(a.rescale)))) if a.rescale > 1 and r.random() < a.rescale_p
                  else 1.0 for _ in idx]
        pls = [transform_params(labels[n], g.k, s_, g.flip) for n, g, s_ in zip(idx, augs, scales)] if cfg.plattice else None
        fls = [transform_flow(flows[n], g.k, g.flip, s_) for n, g, s_ in zip(idx, augs, scales)] if flows else None
        if cfg.layout_ch:
            z, c, zl, lay = noise_batch_layout(model, a.seed, a.batch, a.patch, r, "cpu")
            stages = None
        else:
            origins = []
            (z, c, stages), zl, lay = noise_batch(model, a.seed, a.batch, a.patch, r, "cpu", plattices=pls, with_stages=True, flows=fls,
                                                  origins=origins), None, None
        refs, encs = [], []
        for n, aug, s_ in zip(idx, augs, scales):
            ex = exemplars[n]
            refs.append(aug(crop_scaled(stacks[n] if a.height else ex, n_out, s_, r)))
            encs.append(aug(crop_scaled(ex, a.enc_crop, s_, r)))
        pcs = []                               # (sample, lattice over the output patch, photo pieces in the sample's colours)
        if pieces and not cfg.layout_ch:
            for k, (n, g) in enumerate(zip(idx, augs)):
                if n in pieces:
                    means, within, typed, shape = pieces[n]
                    if g.M is not None:
                        means = {t: (m @ g.M.T * g.gain).clamp(0, 1) for t, m in means.items()}
                        within = within * g.gain
                    # the joint profile is in px from the joint: only for samples shown at the photo's own scale
                    if shape is not None:
                        (pt, gpt), qt = shape
                        shape = ((pt * g.gain, gpt * g.gain) if pt is not None else (None, None), qt * g.gain) if scales[k] == 1.0 else None
                    px, py = origins[k]
                    pcs.append((k, param_lattice_field(a.seed, px, py, a.patch, a.patch, pls[k], stride=1), (means, within, typed), shape))
        if cfg.joint_mask:
            jd = torch.from_numpy(np.stack([joint_distance(a.seed, px, py, a.patch, a.patch, pls[k])
                                            for k, (px, py) in enumerate(origins)]))[:, None]
            pcs = (pcs, jd)
        return z, c, torch.stack(refs), torch.stack(encs), r, zl, lay, stages, idx, pcs

    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=a.prefetch)
    K = a.accum
    assert K >= 1 and (K == 1 or disc is None), "--accum needs no detector (--w-adv 0)"
    last = a.steps * K                        # batches are numbered 1.. ; with K = 1 batch b is step b, as before
    first = start * K + 1
    pending = {b: pool.submit(make_batch, b) for b in range(first, min(first + a.prefetch, last + 1))}
    for b in range(first, last + 1):
        step, micro = (b - 1) // K + 1, (b - 1) % K
        z, c, ref, xb, rng, zl, lay, stages, idx, pcs = pending.pop(b).result()
        if b + a.prefetch <= last:
            pending[b + a.prefetch] = pool.submit(make_batch, b + a.prefetch)
        z, ref, xb = z.to(a.device, non_blocking=True), ref.to(a.device), xb.to(a.device)
        zl = None if zl is None else zl.to(a.device)
        stages = None if stages is None else [t.to(a.device, non_blocking=True) for t in stages]
        code = enc(xb)
        if own is not None:
            code = code + own[torch.tensor([oi[n] for n in idx], device=a.device)]
        gen = model(z, code, zl=zl, lay=lay, stages=stages, layers=cfg.joint_mask)[..., c:c + a.patch, c:c + a.patch]
        if cfg.joint_mask:
            pcs, jd = pcs
            gen = composite(gen, jd.to(a.device, non_blocking=True), cfg.out_ch)
        oy, ox = rng.randrange(ALIGN), rng.randrange(ALIGN)        # as random_align, keeping the offset for the lattice
        gen = gen[..., oy:oy + n_out, ox:ox + n_out]
        zero = torch.zeros((), device=a.device)
        gen_full, ref_full = gen, ref.float()
        if a.height:
            gh, rh = gen[:, 3:4].expand(-1, 3, -1, -1), ref[:, 3:4].expand(-1, 3, -1, -1)
            gen, ref = gen[:, :3], ref[:, :3]
            fg, fr = vgg.feats(gen), vgg.feats(ref)
            fgh, frh = vgg.feats(gh), vgg.feats(rh)
            l_vgg = vgg.sw(fg, fr)
            cpl = [k for k, n in enumerate(idx) if relief[n] >= a.couple_min_relief]     # samples that get the coupling
            sub = lambda fs: [f[cpl] for f in fs]
            l_h = vgg.sw(fgh, frh) + (a.w_hjoint * vgg.sw(vgg.joint(sub(fg), sub(fgh)), vgg.joint(sub(fr), sub(frh))) * len(cpl) / len(idx)
                                      if a.w_hjoint and cpl else zero)
            l_h = l_h + (gh.mean((2, 3)) - rh.mean((2, 3))).abs().mean() + (gh.std((2, 3)) - rh.std((2, 3))).abs().mean()
            l_hac = autocorr_loss(gh, rh, a.ac_lag) if a.w_ac else zero
            l_hcor = (color_height_loss(torch.cat([gen, gh[:, :1]], 1)[cpl], torch.cat([ref, rh[:, :1]], 1)[cpl]) * len(cpl) / len(idx)
                      if cpl else zero)
            l_hfine = slope_loss(gh[:, :1], rh[:, :1]) * a.w_slope + spectrum_loss(gh, rh) * a.w_spec
        else:
            l_vgg = vgg(gen, ref); l_h = l_hac = l_hcor = l_hfine = zero
        l_col = color_stats_loss(gen, ref)
        l_ccol = coarse_color_loss(gen, ref) if a.w_coarse_color else zero
        l_pc = (sum(piece_color_loss(gen[k], f[:, oy:oy + n_out, ox:ox + n_out].to(a.device), (
                    {t: m.to(a.device) for t, m in tg[0].items()}, tg[1], tg[2])) for k, f, tg, _ in pcs) / len(idx)
                if a.w_piece_color and pcs else zero)
        l_ps = (sum(piece_shape_loss(gen[k], f[:, oy:oy + n_out, ox:ox + n_out].to(a.device), sh) for k, f, _, sh in pcs) / len(idx)
                if a.w_piece_shape and pcs else zero)
        l_line = line_loss(gen, ref) if a.w_line else zero
        l_blot = blotch_loss(gen, ref) if a.w_blotch else zero
        if a.w_zoom:                          # crops enlarged 2x: a 1-2 px crack becomes 2-4 px to VGG
            zf = a.zoom_factor
            hq, wq = gen.shape[-2] // zf, gen.shape[-1] // zf
            zoom = lambda t: F.interpolate(t[..., :hq, :wq], scale_factor=zf, mode="bilinear", align_corners=False)
            l_zoom = vgg.sw(vgg.feats(zoom(gen)), vgg.feats(zoom(ref)))
        else:
            l_zoom = zero
        l_spec = spectrum_loss(gen, ref)
        l_pat = patchiness_loss(gen, ref)
        l_ac = autocorr_loss(gen, ref, a.ac_lag) if a.w_ac else zero
        l_patch = (sum(multiscale_swd(gen[k:k + 1], ref[k:k + 1, :3], whiten[n]) for k, n in enumerate(idx)) / len(idx)
                   if a.w_patch else zero)
        if disc is not None and step > a.adv_start:
            disc.requires_grad_(False)
            l_adv = g_loss(disc, gen_full, code)
            disc.requires_grad_(True)
        else:
            l_adv = zero
        loss = (a.w_blotch * l_blot + a.w_piece_shape * l_ps + a.w_piece_color * l_pc + a.w_line * l_line + a.w_coarse_color * l_ccol + a.w_adv * l_adv + a.w_vgg * l_vgg + a.w_zoom * l_zoom + a.w_patch * l_patch + a.w_color * l_col + a.w_spec * l_spec + a.w_patchy * l_pat + a.w_ac * l_ac
                + a.w_height * l_h + a.w_ac * l_hac + a.w_hcorr * l_hcor + l_hfine)
        if micro == 0:
            opt.zero_grad(set_to_none=True)
            if opt_own is not None:
                opt_own.zero_grad(set_to_none=True)
        (loss / K).backward()
        if micro < K - 1:
            continue
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        if opt_own is not None:                # same schedule as the network, 10x the rate
            for g in opt_own.param_groups:
                g["lr"] = own_lr * opt.param_groups[0]["lr"] / a.lr
            torch.nn.utils.clip_grad_norm_([own], 1.0); opt_own.step()
        dacc = []
        if disc is not None:                  # the detector learns on this step's crops; R1 every 4 steps, 4x weight
            l_d, dacc = d_loss(disc, ref_full, gen_full.detach(), code, r1=4 * a.adv_r1 if step % 4 == 0 else 0.0)
            opt_d.zero_grad(set_to_none=True); l_d.backward(); opt_d.step()
        if step % 100 == 0 or step == 1:
            print(f"step {step:6d}  loss {loss.item():.4f} (vgg {l_vgg.item():.4f} col {l_col.item():.4f} "
                  f"patch {l_patch.item():.3f} zoom {l_zoom.item():.4f}" + (f" ccol {l_ccol.item():.4f}" if a.w_coarse_color else "") + (f" piece {float(l_pc):.4f}" if a.w_piece_color else "") + (f" pshape {float(l_ps):.4f}" if a.w_piece_shape else "") + (f" line {l_line.item():.4f}" if a.w_line else "") + (f" blotch {l_blot.item():.4f}" if a.w_blotch else "") + f" spec {l_spec.item():.3f} patchy {l_pat.item():.3f} ac {l_ac.item():.3f}"
                  + (f" height {l_h.item():.4f} hac {l_hac.item():.3f} hcorr {l_hcor.item():.3f} hfine {l_hfine.item():.3f}" if a.height else "")
                  + (f" adv {l_adv.item():.3f} dacc {'/'.join(f'{v:.2f}' for v in dacc)}" if disc is not None else "") + f")  {time.time()-t0:6.0f}s", flush=True)
        if step % 500 == 0 or step == a.steps:
            torch.save({"model": model.state_dict(), "enc": enc.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step,
                        **({"own": {n: own[i].detach().cpu() for n, i in oi.items()}, "opt_own": opt_own.state_dict()}
                           if own is not None else {}),
                        **({"disc": disc.state_dict(), "opt_d": opt_d.state_dict()} if disc is not None else {})}, state_path)
        if step % 1000 == 0 or step == a.steps:
            save_model()
            model.eval(); enc.eval()
            with torch.no_grad():
                show = {n: hold_ex[n] for n in sorted(hold_ex)[:8]}
                show.update({n: exemplars[n] for n in names[:4]})
                montage(model, enc, show, list(show), a.seed, a.device, labels=labels, heights=heights or None, flows=flows or None).save(os.path.join(a.out, f"samples_{step:06d}.png"))
            model.train(); enc.train()


if __name__ == "__main__":
    main()
