"""General tilings (texsynth.tiling): drawing them exactly anywhere, turning them, and measuring them from photos."""
import numpy as np
import pytest
import torch

from texsynth import tiling as T
from texsynth.noise import param_lattice_field, transform_params


def _hexagons(w=60.0, M=64):
    a, b = np.array([w, 0.0]), np.array([w / 2, w * np.sqrt(3) / 2])
    t = (np.arange(M) + 0.5) / M
    U, V = np.meshgrid(t, t)
    X, Y = U * a[0] + V * b[0], U * a[1] + V * b[1]
    pts = [i * a + j * b for i in range(-1, 3) for j in range(-1, 3)]
    d = np.sort(np.stack([np.hypot(X - p[0], Y - p[1]) for p in pts]), 0)
    return T.encode(a, b, *T.pieces_from_joints((d[1] - d[0]) < w * 0.06, a, b))


def _photo(params, n=768, seed=5, alternate=False):
    f = param_lattice_field(seed, 0, 0, n, n, params, stride=1).numpy()
    v = 0.5 + (0.25 * np.sign(f[1]) if alternate else 0.12 * np.tanh(f[0] / 2))
    g = np.where(np.minimum(f[4], f[5]) * 12 < 2.0, 0.15, v) + 0.02 * np.random.default_rng(seed).standard_normal((n, n))
    return np.repeat(g.clip(0, 1)[..., None], 3, 2)


def test_hexagons_are_drawn_one_piece_per_repeat_with_one_value_each():
    p = _hexagons()
    a, b, ids, *_ = T.decode(p)
    assert ids.max() == 0
    f = param_lattice_field(5, 0, 0, 300, 300, p, stride=1)
    inner = f[4] > 0.5                                       # away from the joints
    vals = torch.unique(f[0][inner])
    area = 60 * 60 * np.sqrt(3) / 2
    assert abs(len(vals) - 300 * 300 / area) < 0.5 * 300 * 300 / area     # about one value per hexagon


def test_a_ground_that_runs_on_between_the_stones_is_no_tiling():
    """One round stone in each repeat, and a ground between them: taken as a piece, it would get joints where the repeat ends."""
    M, w = 64, 120.0
    t = (np.arange(M) + 0.5) / M - 0.5
    r = np.hypot(*np.meshgrid(t, t)) * w
    a, b = np.array([w, 0.0]), np.array([0.0, w])
    assert T.pieces_from_joints(np.abs(r - 30) < 2, a, b) is None


@pytest.mark.parametrize("make", [lambda: _hexagons(), lambda: T.pinwheel(51.25)], ids=["hexagons", "pinwheel"])
@pytest.mark.parametrize("stride", [1, 2, 4])
def test_tiling_window_is_the_crop_of_a_larger_window_at_far_offsets(stride, make):
    p = make()
    for o in (0, 10 ** 6 + 7, 2 ** 48 + 3, -2 ** 47 + 5):
        a = param_lattice_field(5, o, o + 2, 40, 40, p, stride=stride)
        b = param_lattice_field(5, o - 3, o - 1, 50, 50, p, stride=stride)
        assert torch.equal(a, b[:, 3:43, 3:43])


def test_encode_decode_round_trip():
    p = _hexagons()
    a, b, ids, ou, ov, dist, rel = T.decode(p)
    q = T.encode(a, b, ids, ou, ov, dist, rel)
    assert q[12] == p[12] and q[7:11] == p[7:11]


@pytest.mark.parametrize("k, flip", [(1, False), (2, True), (3, False), (0, True)])
def test_turning_the_params_turns_the_tiling(k, flip):
    """The joints of the tiling of a turned photo are the turned joints (up to a shift: the tiling is hashed)."""
    p = _hexagons(48.0)
    n = 192
    j0 = (param_lattice_field(5, 0, 0, n, n, p, stride=1)[4] * 12 < 1.5).float()
    j0 = torch.rot90(j0, k, (0, 1))
    if flip:
        j0 = j0.flip(1)
    def corr(j1):
        A = np.fft.rfft2(j0.numpy() - j0.mean().item())
        B = np.fft.rfft2(j1.numpy() - j1.mean().item())
        c = np.fft.irfft2(A * np.conj(B), s=(n, n))
        return c.max() / np.sqrt(((j0 - j0.mean()) ** 2).sum().item() * ((j1 - j1.mean()) ** 2).sum().item())

    def joints(q):
        return (param_lattice_field(5, 0, 0, n, n, q, stride=1)[4] * 12 < 1.5).float()
    assert corr(joints(transform_params(p, k, 1.0, flip))) > 0.75                  # thin joints: pixels differ
    assert corr(joints(transform_params(p, k + 1, 1.0, flip))) < 0.3                # a wrong turn does not match


@pytest.mark.parametrize("params, area, pieces", [
    ("hex", 60 * 60 * np.sqrt(3) / 2, 1),
    ((150, 55, 0.5, 0, 1, 1), 150 * 55, 1),                   # running bond: one brick per repeat
    ((180, 60, 0, 0, 1, 1, 5), 2 * 180 * 60, 2),              # herringbone at 45 degrees: two bricks
    ((85, 85, 0, 0, 1, 1, 0, 18), 85 * 85, 2),                # octagon and square
    ((120, 60, 0, 0, 1, 1, 2), 2 * 120 * 120, 4),             # basketweave: two squares of two bricks
])
def test_tilings_are_measured_from_photos(params, area, pieces):
    p, info = T.detect_tiling(_photo(_hexagons() if params == "hex" else params))
    assert p is not None, info
    a, b = np.array(info["a"]), np.array(info["b"])
    assert abs(abs(a[0] * b[1] - a[1] * b[0]) / area - 1) < 0.03, info
    assert info["pieces"] == pieces, info


def test_alternating_tiles_repeat_over_two_tiles():
    """A chequerboard repeats over two tiles, one of each colour: two pieces, each with its own type value."""
    p, info = T.detect_tiling(_photo((96, 96, 0, 0, 1, 1, 8), alternate=True))
    a, b = np.array(info["a"]), np.array(info["b"])
    assert abs(abs(a[0] * b[1] - a[1] * b[0]) / (2 * 96 * 96) - 1) < 0.03 and info["pieces"] == 2, info


def test_noise_has_no_tiling():
    rng = np.random.default_rng(0)
    img = rng.random((768, 768, 3))
    for _ in range(3):
        img = (img + np.roll(img, 1, 0) + np.roll(img, 1, 1)) / 3
    p, info = T.detect_tiling(img)
    assert p is None, info


def test_pinwheel_is_a_big_square_four_rectangles_and_four_small_squares():
    for mirror in (False, True):
        _, _, ids, ou, ov, *_ = T.decode(T.pinwheel(50.0, mirror))
        share = sorted(np.bincount(ids.ravel()) / ids.size)
        assert len(share) == 9 and not ou.any() and not ov.any()
        assert np.allclose(share, [1 / 16] * 4 + [2 / 16] * 4 + [4 / 16], atol=0.012)


def test_pinwheel_is_drawn_the_same_at_far_offsets_and_by_separate_calls():
    p = T.pinwheel(51.25)
    a = param_lattice_field(9, 10 ** 6, -10 ** 6, 64, 64, p, stride=1)
    assert torch.equal(a, param_lattice_field(9, 10 ** 6, -10 ** 6, 64, 64, p, stride=1))
    f = param_lattice_field(9, 0, 0, 410, 410, p, stride=1)
    assert len(torch.unique(f[0][f[4] > 0.5])) in range(30, 60)     # 9 pieces per 205 px repeat, about 4 repeats


def test_a_model_with_a_tiling_saves_and_loads_its_params(tmp_path):
    from texsynth import checkpoint
    from texsynth.model import GenConfig, Generator
    p = T.pinwheel(51.25)
    checkpoint.save(tmp_path / "m.pt", Generator(GenConfig(n_textures=1, widths=(8, 8, 8))), ["t"], 1,
                    lattice_params={"t": p, "g": (100.0, 50.0, 0.5, 0, 1.0, 1.0)})
    q = checkpoint.load_lattice_params(tmp_path / "m.pt")
    assert q["t"] == tuple(p) and q["g"] == (100.0, 50.0, 0.5, 0.0, 1.0, 1.0)
