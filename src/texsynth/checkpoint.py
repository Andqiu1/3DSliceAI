"""Save / load a shared texture model and its texture codes."""
import torch

from .model import GenConfig, Generator


def save(path, model, names, seed, extra_codes=None):
    """names[i] is the texture of embedding row i; extra_codes: {name: (embed_dim,)} for textures
    fitted afterwards with the generator frozen."""
    torch.save({"cfg": model.cfg.to_dict(), "state": model.state_dict(), "names": list(names),
                "seed": seed, "extra_codes": {k: v.detach().cpu() for k, v in (extra_codes or {}).items()}},
               path)


def load(path, device="cpu"):
    """Returns (model in eval mode, {name: code}, seed)."""
    ck = torch.load(path, map_location="cpu")
    model = Generator(GenConfig.from_dict(ck["cfg"]))
    model.load_state_dict(ck["state"])
    model.to(device).eval()
    codes = {n: model.embed.weight[i].detach().clone() for i, n in enumerate(ck["names"])}
    codes.update({k: v.to(device) for k, v in ck.get("extra_codes", {}).items()})
    return model, codes, ck["seed"]
