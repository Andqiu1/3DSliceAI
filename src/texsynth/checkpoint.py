"""Save / load a shared texture model, its texture codes and (optionally) its exemplar encoder."""
import torch

from .model import GenConfig, Generator


def save(path, model, names, seed, extra_codes=None, encoder=None, lattice_params=None):
    """names[i] is the texture of embedding row i; extra_codes: {name: (embed_dim,)} for textures
    whose code was fitted afterwards with the generator frozen, or computed by the encoder.
    encoder: an `ExemplarEncoder`; only its small trainable network is stored (the VGG backbone is
    public and reloaded from torchvision)."""
    ck = {"cfg": model.cfg.to_dict(), "state": model.state_dict(), "names": list(names),
          "seed": seed, "extra_codes": {k: v.detach().cpu() for k, v in (extra_codes or {}).items()}}
    if lattice_params:
        ck["lattice_params"] = {k: tuple(float(x) for x in v) for k, v in lattice_params.items()}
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
