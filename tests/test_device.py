"""CPU and GPU modes: device selection, and GPU output checked against the CPU when a GPU exists."""
import numpy as np
import pytest
import torch

from texsynth import device as device_module
from texsynth.device import gpu_name, pick_device, use_exact_gpu_math
from texsynth.model import GenConfig, Generator
from texsynth.region import generate_region
from texsynth.slicing import CutPlane, cut_face

torch.manual_seed(0)
MODEL = Generator(GenConfig()).eval()
needs_gpu = pytest.mark.skipif(gpu_name() is None, reason="PyTorch cannot use a GPU on this machine")


def test_cpu_mode_is_always_cpu(monkeypatch):
    monkeypatch.setattr(device_module, "gpu_name", lambda: "cuda")
    assert pick_device("cpu") == "cpu"


@pytest.mark.parametrize("gpu", ["cuda", "mps"])
def test_auto_and_gpu_modes_use_the_gpu_when_there_is_one(monkeypatch, gpu):
    monkeypatch.setattr(device_module, "gpu_name", lambda: gpu)
    assert pick_device("auto") == gpu
    assert pick_device("gpu") == gpu
    assert pick_device() == gpu


def test_without_a_gpu_auto_falls_back_and_gpu_mode_fails_clearly(monkeypatch):
    monkeypatch.setattr(device_module, "gpu_name", lambda: None)
    assert pick_device("auto") == "cpu"
    with pytest.raises(RuntimeError, match="--device cpu"):
        pick_device("gpu")


def test_explicit_device_names_pass_through():
    assert pick_device("cuda:1") == "cuda:1"
    assert pick_device("mps") == "mps"
    with pytest.raises(RuntimeError):
        pick_device("not-a-device")


def test_exact_gpu_math_turns_off_the_shortcuts():
    use_exact_gpu_math()
    assert not torch.backends.cudnn.allow_tf32
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.benchmark


def test_cut_face_takes_a_device():
    plane = CutPlane.from_point_normal((0, 0, 1.5), (0, 0, 1), 100.0)
    color, height = cut_face(plane, 5, 0, 0, 48, 40, MODEL, device=pick_device("cpu"))
    assert color.shape == (40, 48, 3) and height.shape == (40, 48)


@needs_gpu
def test_gpu_region_matches_cpu_within_one_level():
    use_exact_gpu_math()
    on_cpu = generate_region(MODEL, 5, 10**6, -40, 160, 120, device="cpu")
    on_gpu = generate_region(MODEL, 5, 10**6, -40, 160, 120, device=pick_device("gpu"))
    assert np.abs(on_cpu.astype(int) - on_gpu.astype(int)).max() <= 1


@needs_gpu
def test_gpu_tiles_match_a_single_shot():
    use_exact_gpu_math()
    gpu = pick_device("gpu")
    one = generate_region(MODEL, 5, -100, 40, 300, 260, tile=10_000, device=gpu)
    tiled = generate_region(MODEL, 5, -100, 40, 300, 260, tile=64, device=gpu)
    assert np.abs(one.astype(int) - tiled.astype(int)).max() <= 1
    assert (one != tiled).mean() < 1e-3
