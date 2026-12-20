"""Save / load a shared texture model, its texture codes and (optionally) its exemplar encoder."""
import torch

from .model import GenConfig, Generator


def save(path, model, names, seed, extra_codes=None, encoder=None):
    """names[i] is the texture of embedding row i; extra_codes: {name: (embed_dim,)} for textures
    whose code was fitted afterwards with the generator frozen, or computed by the encoder.
    encoder: an `ExemplarEncoder`; only its small trainable network is stored (the VGG backbone is
    public and reloaded from torchvision)."""
    ck = {"cfg": model.cfg.to_dict(), "state": model.state_dict(), "names": list(names),
          "seed": seed, "extra_codes": {k: v.detach().cpu() for k, v in (extra_codes or {}).items()}}
    if encoder is not None:
        ck["encoder"] = {"embed_dim": encoder.embed_dim, "hidden": encoder.hidden,
                         "state": {k: v.detach().cpu() for k, v in encoder.net.state_dict().items()}}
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
    enc = ExemplarEncoder(e["embed_dim"], e["hidden"])
    enc.net.load_state_dict(e["state"])
    return enc.to(device).eval()
