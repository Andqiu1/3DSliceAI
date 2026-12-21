"""Choosing where the network runs: on the CPU or on a GPU.

Noise hashing always runs on the CPU with integer arithmetic, so the input to
the network is identical in both modes.  Only the network itself moves.
"""

from __future__ import annotations

import torch


def gpu_name() -> str | None:
    """Torch device name of this machine's GPU: "cuda" (NVIDIA), "mps" (Apple), or None."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return None


def pick_device(mode: str = "auto") -> str:
    """Turn a mode into a torch device name.

    "cpu" always runs on the CPU.  "gpu" runs on the GPU and raises if PyTorch
    cannot use one.  "auto" uses the GPU when there is one and the CPU
    otherwise.  Any other value is taken as an explicit torch device name,
    such as "cuda:1" or "mps".
    """
    if mode == "cpu":
        return "cpu"
    if mode in ("auto", "gpu"):
        gpu = gpu_name()
        if gpu is not None:
            return gpu
        if mode == "auto":
            return "cpu"
        raise RuntimeError(
            f"GPU mode was requested, but this PyTorch build ({torch.__version__}) cannot use a GPU "
            "on this machine. Install a GPU build of PyTorch, or run with --device cpu."
        )
    return str(torch.device(mode))


def sync(device) -> None:
    """Wait until the GPU has finished what it was given, so a clock around a call times the work itself.
    Does nothing on the CPU."""
    name = str(device)
    if name.startswith("cuda"):
        torch.cuda.synchronize()
    elif name.startswith("mps"):
        torch.mps.synchronize()


def use_exact_gpu_math() -> None:
    """Turn off the CUDA shortcuts that trade precision or repeatability for speed.

    On recent NVIDIA GPUs PyTorch lets convolutions use reduced-precision TF32
    by default, and cuDNN's benchmark mode may pick a different algorithm for
    each input size.  Either can make two tiles of one region disagree
    slightly.  Call this before generating regions on a GPU.  Training does
    not need it.  It has no effect on the CPU.
    """
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
