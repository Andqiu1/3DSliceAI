"""Save / load a shared texture model, its texture codes and (optionally) its exemplar encoder."""
import numpy as np
import torch

from .model import GenConfig, Generator


def save(path, model, names, seed, extra_codes=None, encoder=None, lattice_params=None, flow_params=None, own_codes=None):
    """names[i] is the texture of embedding row i; extra_codes: {name: (embed_dim,)} for textures
    whose code was fitted afterwards with the generator frozen, or computed by the encoder.
    encoder: an `ExemplarEncoder`; only its small trainable network is stored (the VGG backbone is
    public and reloaded from torchvision).  own_codes: {name: (embed_dim,)} learned per-texture offsets that
    train_universal.py --own-codes adds to the encoder's code; already included in extra_codes, kept apart so a
    later stage can start from them."""
    ck = {"cfg": model.cfg.to_dict(), "state": model.state_dict(), "names": list(names),
          "seed": seed, "extra_codes": {k: v.detach().cpu() for k, v in (extra_codes or {}).items()}}
    if lattice_params:
        ck["lattice_params"] = {k: tuple(x if isinstance(x, str) else float(x) for x in v)      # a tiling ends in its map (text)
                               for k, v in lattice_params.items()}
    if own_codes:
        ck["own_codes"] = {k: v.detach().cpu() for k, v in own_codes.items()}
    if flow_params:
        ck["flow_params"] = {k: tuple(float(x) for x in v) for k, v in flow_params.items()}
    if encoder is not None:
        ck["encoder"] = {"embed_dim": encoder.embed_dim, "hidden": encoder.hidden, "ac_lags": encoder.ac_lags,
                         "crop": encoder.crop, "full": True, "state": encoder.state()}
    torch.save(ck, path)


def load(path, device="cpu"):
    """Returns (model in eval mode, {name: code}, seed)."""
    ck = torch.load(path, map_location="cpu")
    model = Generator(GenConfig.from_dict(ck["cfg"]))
    model.load_state_dict(ck["state"])
    model.to(device).eval()
    codes = {n: model.embed.weight[i].detach().clone() for i, n in enumerate(ck["names"]) if not n.startswith("_")}
    codes.update({k: v.to(device) for k, v in ck.get("extra_codes", {}).items()})
    return model, codes, ck["seed"]


def load_encoder(path, device="cpu"):
    """The exemplar encoder stored with a checkpoint, or None.  Needs the VGG-19 weights on first use."""
    from .encoder import ExemplarEncoder
    ck = torch.load(path, map_location="cpu")
    if "encoder" not in ck:
        return None
    e = ck["encoder"]
    enc = ExemplarEncoder(e["embed_dim"], e["hidden"], e.get("ac_lags", 0), e.get("crop", 256))
    if e.get("full"):
        enc.load_state_dict(e["state"])
    else:                                         # first format: only the MLP, with a LayerNorm as its first layer
        sd = {k[2:]: v for k, v in e["state"].items() if k.startswith("0.")}
        enc.ln_vgg.load_state_dict({"weight": sd["weight"], "bias": sd["bias"]})
        enc.net.load_state_dict({str(int(k.split(".")[0]) - 1) + "." + k.split(".")[1]: v
                                 for k, v in e["state"].items() if not k.startswith("0.")})
    return enc.to(device).eval()


def load_lattice_params(path):
    """{texture name: parametric-lattice parameters} stored with a checkpoint (empty if none)."""
    return torch.load(path, map_location="cpu").get("lattice_params", {})


def load_flow_params(path):
    """{texture name: grain direction and gains, see `flow.flow_params_for`} stored with a checkpoint (empty if none)."""
    return torch.load(path, map_location="cpu").get("flow_params", {})


def expand_state(old_state, model, new_scale=0.0, seed=0):
    """Load `old_state` (a Generator state dict) into `model`, a Generator with the same layers but more input
    channels in some convolutions (new inputs appended after the old ones, e.g. stone cells or streaks).  The weights
    of the new input channels start at zero, so the model computes exactly what the old one did until training
    moves them; with `new_scale` > 0 they start random instead, each new input's weights as large as `new_scale`
    times the old inputs' average (zero weights let training ignore the new inputs: after 1,000 steps they had grown
    to under a tenth of the old ones).  Returns the names of the expanded tensors."""
    new_state = model.state_dict()
    grown = []
    for k, v in old_state.items():
        if k not in new_state:
            raise KeyError(f"{k} is not in the new model")
        t = new_state[k]
        if t.shape == v.shape:
            new_state[k] = v.clone()
        elif t.dim() == 4 and t.shape[0] == v.shape[0] and t.shape[2:] == v.shape[2:] and t.shape[1] > v.shape[1]:
            w = torch.zeros_like(t)
            w[:, :v.shape[1]] = v
            if new_scale > 0:
                per_input = v.pow(2).sum(dim=(0, 2, 3)).sqrt().mean()
                std = new_scale * per_input / np.sqrt(v.shape[0] * v.shape[2] * v.shape[3])
                g = torch.Generator().manual_seed(seed)
                w[:, v.shape[1]:] = torch.randn(w[:, v.shape[1]:].shape, generator=g) * std
            new_state[k] = w
            grown.append(k)
        else:
            raise ValueError(f"{k}: {tuple(v.shape)} cannot grow into {tuple(t.shape)}")
    model.load_state_dict(new_state)
    return grown
