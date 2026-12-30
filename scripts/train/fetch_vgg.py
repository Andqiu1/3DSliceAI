"""One-time download of the VGG-19 ImageNet weights used by the training loss.

Official torchvision weights from download.pytorch.org (~575 MB), stored in PyTorch's per-user
cache (~/.cache/torch/hub/checkpoints), never in this repo.  The file name carries a SHA-256
prefix (dcbb9e9d) which torch verifies, so everyone ends up with the identical file.
Training, reading a new photo and one test (tests/test_normal_guide.py) need this and also download it by
themselves; generating textures does not.
"""
from torchvision.models import VGG19_Weights, vgg19

if __name__ == "__main__":
    vgg19(weights=VGG19_Weights.IMAGENET1K_V1)
    print("VGG-19 weights ready (checksum verified).")
