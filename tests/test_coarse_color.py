import torch

from texsynth.loss import coarse_color_loss, color_stats_loss


def _bricks(colors, seed, n=128, size=32):
    """Bricks of `size` px, each one of `colors` at random, with fine speckle."""
    g = torch.Generator().manual_seed(seed)
    k = n // size
    pick = torch.randint(len(colors), (k, k), generator=g)
    img = torch.tensor(colors)[pick].permute(2, 0, 1)                         # (3, k, k)
    img = img.repeat_interleave(size, 1).repeat_interleave(size, 2)
    return (img + 0.02 * torch.randn(3, n, n, generator=g)).clamp(0, 1)[None]


def test_coarse_color_tells_mixed_bricks_from_bricks_of_one_average_colour():
    blue, brown = [0.30, 0.35, 0.55], [0.45, 0.33, 0.22]
    ref = _bricks([blue, brown], 1)
    same = _bricks([blue, brown], 2)                                          # the same kind of wall
    grey = ref.mean((2, 3), keepdim=True).expand_as(ref).clone()
    grey = grey + (ref - ref.mean((2, 3), keepdim=True))[..., torch.randperm(128)][..., torch.randperm(128), :]
    # the shuffled wall keeps every pixel colour (same mean and covariance) but mixes them inside each brick
    assert abs(color_stats_loss(grey, ref).item()) < 0.01
    assert coarse_color_loss(grey, ref).item() > 4 * coarse_color_loss(same, ref).item()


def test_coarse_color_has_gradients_and_skips_scales_larger_than_the_crop():
    ref = _bricks([[0.2, 0.2, 0.2], [0.8, 0.6, 0.4]], 3, n=48, size=16)
    gen = torch.full_like(ref, 0.5, requires_grad=True)
    loss = coarse_color_loss(gen, ref)                                        # 32 px pooling needs 64 px: skipped
    loss.backward()
    assert loss.item() > 0 and gen.grad.abs().sum() > 0
    assert coarse_color_loss(torch.rand(1, 3, 8, 8), torch.rand(1, 3, 8, 8)).item() == 0.0
