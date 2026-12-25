"""Colour piece by piece (loss.piece_color_loss), thin lines (loss.line_loss) and stone cells per texture."""
import numpy as np
import torch

from texsynth.layout_detect import place_lattice, piece_typed
from texsynth.loss import line_loss, piece_color_loss, piece_color_stats
from texsynth.noise import build_input, cells_gain, param_lattice_field

CHEQ = (96.0, 96.0, 0, 0, 1.0, 1.0, 8)


def _tiles(seed=3, n=384, mixed=False):
    """A chequerboard photo: light and dark tiles (or, mixed, both colours inside every tile) with dark joints."""
    f = param_lattice_field(seed, 0, 0, n, n, CHEQ, stride=1)
    rng = np.random.default_rng(0)
    if mixed:
        v = 0.5 + 0.12 * torch.from_numpy(np.sign(rng.standard_normal((n // 8, n // 8)))).repeat_interleave(8, 0).repeat_interleave(8, 1).float()
    else:
        v = 0.5 + 0.12 * f[1]
    v = torch.where(torch.minimum(f[4], f[5]) * 12 < 2, torch.full_like(v, 0.2), v)
    return v[None].expand(3, -1, -1).clone(), f


def test_photo_pieces_come_out_light_and_dark_and_mixed_tiles_cost_more():
    img, _ = _tiles()
    rgb = img.permute(1, 2, 0).numpy().astype(np.float64)
    st = piece_color_stats(img, place_lattice(rgb, CHEQ, 3), typed=piece_typed(CHEQ))
    m = {t: float(v.mean()) for t, v in st[0].items()}
    assert abs(m[1.0] - m[-1.0]) > 0.2 and st[1] < 0.02
    good, f = _tiles(seed=3)
    bad, _ = _tiles(seed=3, mixed=True)
    assert float(piece_color_loss(good, f, st)) < 0.2 < float(piece_color_loss(bad, f, st))


def test_line_loss_tells_thin_cracks_from_blobs():
    n = 256
    base = torch.full((1, 3, n, n), 0.6)
    crack, blob = base.clone(), base.clone()
    for y in range(20, n, 40):
        crack[..., y:y + 2, :] = 0.3
    yy, xx = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    for cy in range(20, n, 40):
        for cx in range(20, n, 40):
            blob[..., ((yy - cy) ** 2 + (xx - cx) ** 2) < 64] = 0.3
    torch.manual_seed(0)
    assert float(line_loss(crack, crack)) < 0.01 < float(line_loss(blob, crack))


def test_stone_cells_are_zero_for_textures_without_them():
    on = build_input(4, (), 3, 10, 20, 16, 16, cells=(16, 32), flow=(0.0, 1.0, 0, 0, 1.0, 1.0, 1.0))
    off = build_input(4, (), 3, 10, 20, 16, 16, cells=(16, 32), flow=(0.0, 1.0, 0, 0, 1.0, 1.0, 0.0))
    plain = build_input(4, (), 3, 10, 20, 16, 16, cells=(16, 32))
    assert torch.equal(on, plain) and not off[4:].any() and torch.equal(off[:4], on[:4])
    assert cells_gain(None) == 1.0 and cells_gain((0.0, 1.0, 0, 0, 1.0, 0.0)) == 1.0
