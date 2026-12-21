import numpy as np
import torch
from texsynth.noise import build_input, noise_field


def test_deterministic_and_seeded():
    a = noise_field(7, 5, -3, 40, 30, 8)
    assert torch.equal(a, noise_field(7, 5, -3, 40, 30, 8))
    assert not torch.equal(a, noise_field(8, 5, -3, 40, 30, 8))
    assert not torch.equal(a, noise_field(7, 5, -3, 40, 30, 8, level=1))


def test_windows_agree_on_overlap():
    big = noise_field(1, -50, -50, 100, 100, 4)
    sub = noise_field(1, -10, 20, 30, 25, 4)
    assert torch.equal(big[:, 70:95, 40:70], sub)


def test_exact_at_huge_coordinates():
    # 64-bit lattice coordinates: windows far from the origin are exact and consistent.
    for x0 in (10**6, 2**40, 2**62 - 100, -(2**62)):
        a = noise_field(3, x0, x0, 64, 64, 4)
        b = noise_field(3, x0 + 10, x0 + 5, 20, 20, 4)
        assert torch.equal(a[:, 5:25, 10:30], b)


def test_statistics_and_no_axis_symmetry():
    z = noise_field(0, 0, 0, 256, 256, 8)
    assert abs(z.mean().item()) < 0.02 and abs(z.std().item() - 1) < 0.02
    assert z.abs().max() <= 3 ** 0.5
    t = noise_field(0, 0, 0, 64, 64, 1)[0]
    assert not torch.equal(t, t.T)                      # x and y are hashed differently
    c = noise_field(0, 0, 0, 64, 64, 2)
    assert abs(np.corrcoef(c[0].flatten(), c[1].flatten())[0, 1]) < 0.05   # channels independent
    assert abs(np.corrcoef(z[0, :, :-1].flatten(), z[0, :, 1:].flatten())[0, 1]) < 0.05  # no neighbour correlation


def test_build_input_windows_agree_incl_coarse_levels_and_far_offsets():
    coarse = ((4, 3), (16, 2))
    for x0 in (0, -37, 10**6 + 3, 2**50 - 5, -(2**50)):
        big = build_input(5, coarse, 9, x0 - 70, x0 + 11, 200, 150)
        sub = build_input(5, coarse, 9, x0 - 13, x0 + 40, 61, 77)
        assert big.shape[0] == 5 + 3 + 2
        assert torch.equal(big[:, 29:29 + 77, 57:57 + 61], sub)


def test_coarse_levels_are_smooth_unit_variance_and_independent():
    z = build_input(2, ((4, 1), (16, 1)), 1, -300, -300, 600, 600)
    c4, c16 = z[2], z[3]
    for c, f in ((c4, 4), (c16, 16)):
        assert abs(c.std().item() - 1) < 0.15 and abs(c.mean().item()) < 0.1
        dx = (c[:, 1:] - c[:, :-1]).abs()
        # no hard block edges: the step across a cell boundary is not larger than inside a cell
        edge = dx[:, f - 1::f].mean().item(); inner = dx[:, 1::f].mean().item()
        assert edge < 1.5 * inner + 0.02, (f, edge, inner)
    assert not torch.equal(c4, c16) and not torch.equal(z[0], z[2])


def test_spectrum_loss_flags_a_lattice_weave_and_is_differentiable():
    from texsynth.loss import spectrum_loss
    g = torch.Generator().manual_seed(0)
    crop = lambda: torch.rand(4, 3, 160, 160, generator=g).mul(0.2).add(0.4)
    ref = crop()
    x = torch.arange(160).float()
    weave = 0.05 * torch.sin(2 * torch.pi * x / 4)[None, None, None, :].expand(4, 3, 160, 160)
    diag = 0.05 * torch.sin(2 * torch.pi * (x[None, :] + x[:, None]) / 4)[None, None].expand(4, 3, 160, 160)
    assert spectrum_loss(ref.clone(), ref).item() < 1e-6
    floor = spectrum_loss(crop(), ref).item()                      # statistical noise between two crops
    bad = (crop() + weave).clone().requires_grad_(True)
    loss = spectrum_loss(bad, ref)
    assert loss.item() > 3 * floor
    assert spectrum_loss(crop() + diag, ref).item() > 3 * floor    # diagonal weave is caught too
    loss.backward()
    assert bad.grad is not None and bad.grad.abs().sum() > 0


def test_patchiness_separates_even_from_uneven_structure_and_is_differentiable():
    from texsynth.loss import patchiness, patchiness_loss
    g = torch.Generator().manual_seed(0)
    even = torch.rand(2, 3, 320, 320, generator=g)                          # same fine detail everywhere
    uneven = even.clone()
    uneven[..., :, 160:] = torch.nn.functional.avg_pool2d(uneven[..., :, 160:], 5, 1, 2)   # half the image is smooth
    assert patchiness(uneven).mean() > 3 * patchiness(even).mean()
    x = even.clone().requires_grad_(True)
    patchiness_loss(x, uneven).backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    assert patchiness_loss(uneven, uneven).item() < 1e-6


def test_lattice_field_windows_agree_at_far_offsets_and_depend_on_seed():
    from texsynth.noise import lattice_field, N_LATTICE
    for o in (0, 10**6, 2**40, 2**48, -2**47):
        big = lattice_field(3, o + 10, o - 7, 150, 130)
        sub = lattice_field(3, o + 40, o + 3, 60, 70)
        assert big.shape[0] == N_LATTICE and torch.equal(big[:, 10:80, 30:90], sub)
    assert not torch.equal(lattice_field(3, 0, 0, 40, 40), lattice_field(4, 0, 0, 40, 40))
    assert torch.isfinite(big).all() and big.abs().max() <= 3.0 + 1e-6


def test_lattice_stripes_have_the_stated_pitch():
    """The x-stripe value channel of a pitch changes exactly where a cell border of that pitch lies."""
    from texsynth.noise import lattice_field, LATTICE_PITCHES
    k = 3
    p = LATTICE_PITCHES[k]
    f = lattice_field(1, 0, 0, 400, 4)                       # stage-0 cells, 4 px each
    val = f[8 * k, 0].numpy()                                # channels per pitch: 4 x-stripe, then 4 y-stripe
    changes = np.nonzero(np.diff(val) != 0)[0]
    assert abs(len(changes) - 1600 / p) <= 2
    d = f[8 * k + 3, 0].numpy()                              # border distance: small right at a change
    assert (d[changes] < 4 / 16 + 1e-6).all() or (d[changes + 1] < 4 / 16 + 1e-6).all()
    gaps = np.diff(changes) * 4
    assert abs(np.median(gaps) - p) <= 4


def test_autocorr_loss_sees_the_pitch_of_stripes():
    from texsynth.loss import autocorr_loss, axis_autocorr
    y = torch.arange(192)[None, :].expand(192, 192).float()
    def stripes(p):
        s = (torch.sin(2 * torch.pi * y / p) > 0).float()
        return torch.stack([s, s, s])[None]
    prof = axis_autocorr(stripes(40)[:, 0], 90)[0, 0]          # along x: peak at lag 40, trough at 20
    assert prof[39].item() > 0.8 and prof[19].item() < -0.8
    assert autocorr_loss(stripes(40), stripes(40)).item() < 1e-6
    assert autocorr_loss(stripes(40), stripes(60)).item() > 0.1
    g = torch.Generator().manual_seed(0)
    noise = torch.rand(1, 3, 192, 192, generator=g)
    assert autocorr_loss(noise, stripes(40)).item() > 0.1


def test_encoder_with_autocorr_features_and_old_encoder_format(tmp_path):
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from test_encoder import StubVGG
    from texsynth.encoder import ExemplarEncoder
    from texsynth import checkpoint
    from texsynth.model import Generator, GenConfig
    e = ExemplarEncoder(embed_dim=16, hidden=32, ac_lags=20, crop=64)
    e._vgg = [StubVGG()]
    flat_stripes = (torch.sin(torch.arange(80).float() * 2 * torch.pi / 16) > 0).float()[None, None, :].expand(3, 80, 80)
    a = e.encode(flat_stripes, crops=2)
    b = e.encode(torch.rand(3, 80, 80), crops=2)
    assert a.shape == (16,) and (a - b).abs().max() > 1e-4
    model = Generator(GenConfig(n_textures=1, embed_dim=16, widths=(24, 16, 12)))
    checkpoint.save(tmp_path / "m.pt", model, ["_none"], 1, {}, e)
    e2 = checkpoint.load_encoder(tmp_path / "m.pt"); e2._vgg = [StubVGG()]
    assert e2.ac_lags == 20 and torch.allclose(e2.encode(flat_stripes, crops=2), a, atol=1e-6)
    # the first checkpoint format stored only the MLP (LayerNorm first); it must still load
    old_net = torch.nn.Sequential(torch.nn.LayerNorm(2 * 1472), torch.nn.Linear(2 * 1472, 32), torch.nn.GELU(),
                                  torch.nn.Linear(32, 32), torch.nn.GELU(), torch.nn.Linear(32, 16))
    ck = torch.load(tmp_path / "m.pt")
    ck["encoder"] = {"embed_dim": 16, "hidden": 32, "state": old_net.state_dict()}
    torch.save(ck, tmp_path / "old.pt")
    e3 = checkpoint.load_encoder(tmp_path / "old.pt"); e3._vgg = [StubVGG()]
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(e3(x), old_net(e3.stats(x)), atol=1e-5)


# --- parametric lattice ----------------------------------------------------------------------------------

def _pl(params, x0=0, y0=0, w=64, h=64, seed=5, stride=1):
    from texsynth.noise import param_lattice_field
    return param_lattice_field(seed, x0, y0, w, h, params, stride=stride)


def test_param_lattice_window_is_the_crop_of_a_larger_window_at_far_offsets():
    from texsynth.noise import N_PL
    for params in ((96, 48, 0.5, 0, 1, 1), (120, 0, 0, 0, 1, 0), (0, 72, 0, 0, 0, 0.5), (100, 33, 1 / 3, 1, 1, 0.5)):
        for o in (0, 10**6 + 7, 2**48 + 3, -2**47 + 5):
            big = _pl(params, o - 40, o - 30, 150, 130, stride=4)
            small = _pl(params, o - 1, o + 6, 40, 25, stride=4)
            assert big.shape[0] == N_PL
            assert torch.equal(big[:, 36:61, 39:79], small), (params, o)


def test_param_lattice_depends_on_seed_and_parameters():
    a, b = _pl((96, 48, 0.5, 0, 1, 1), seed=1), _pl((96, 48, 0.5, 0, 1, 1), seed=2)
    c = _pl((96, 48, 0.0, 0, 1, 1), seed=1)
    assert not torch.equal(a, b) and not torch.equal(a, c)


def _joint(dist_row, pitch):
    """Where the borders are along a line, in px modulo the pitch (the border distance is smallest there)."""
    return int(torch.argmin(dist_row[:pitch])) % pitch


def _joints_by_row(params, pitch, **kw):
    f = _pl(params, w=400, h=240, **kw)                       # stride 1: per pixel
    return [_joint(f[2, y], pitch) for y in range(f.shape[1])]


def _circ(a, b, pitch):
    d = (a - b) % pitch
    return min(d, pitch - d)


def test_param_lattice_joints_stack_and_running_bond():
    """Border distance along x is smallest on a joint: joints repeat every 96 px, and the bond shifts each row."""
    stack = _joints_by_row((96, 48, 0.0, 0, 1, 1), 96)
    assert all(_circ(j, stack[0], 96) <= 1 for j in stack)                    # every row has its joints at the same x
    run = _joints_by_row((96, 48, 0.5, 0, 1, 1), 96)
    pos = sorted({run[y] for y in (0, 60, 100, 150, 200)})
    d = {_circ(run[y], run[0], 96) for y in range(0, 240, 3)}
    assert d <= {0, 1, 47, 48, 47} or all(x <= 1 or 47 <= x <= 49 for x in d), d    # two positions, 48 px apart
    assert any(47 <= x <= 49 for x in d) and any(x <= 1 for x in d)
    third = _joints_by_row((96, 48, 1 / 3, 0, 1, 1), 96)
    d3 = {round(_circ(third[y], third[0], 96) / 32) for y in range(0, 240, 3)}
    assert d3 == {0, 1}, d3                                                   # joints at 0, 32, 64 px: three positions


def test_param_lattice_axes_can_be_off_and_vertical_mode_swaps_roles():
    f = _pl((96, 0, 0, 0, 1, 0))                              # vertical lines only
    ych, xch = (3, 5, 8, 9), (2, 4, 6, 7)
    assert f[list(ych)].abs().max() == 0 and f[list(xch)].abs().max() > 0
    assert (f[:, 0] == f[:, 7]).all()                         # constant down the columns: no horizontal structure
    assert _pl((0, 0, 0, 0, 0, 0)).abs().max() == 0           # no structure at all
    # a wall turned 90 degrees: rows run along y, cells are 96 px long along y, columns 48 px wide
    g = _pl((48, 96, 0.5, 1, 1, 1), w=100, h=400)
    pos = [_joint(g[3, :, x], 96) for x in range(0, 100, 7)]  # border distance along y, down a few pixel columns
    cols = [x // 48 for x in range(0, 100, 7)]
    assert len(set(pos)) == 2 or len(set(pos)) == 3           # columns are shifted against each other
    assert max(_circ(a, b, 96) for a in pos for b in pos) in (47, 48, 49)


def test_transform_params_rotation_and_scale():
    from texsynth.noise import transform_params
    p = (96, 48, 0.5, 0, 1.0, 0.5)
    assert transform_params(p, 0, 1.0) == p
    assert transform_params(p, 1, 1.0) == (48, 96, 0.5, 1, 0.5, 1.0)
    assert transform_params(transform_params(p, 1), 1) == p
    assert transform_params(p, 2, 2.0) == (192, 96, 0.5, 0, 1.0, 0.5)


def test_param_lattice_pitch_is_exact_after_a_billion_rows():
    """The row shift is computed from the row index mod the pitch, so a bond of exactly 1/2 never drifts."""
    far = 2**48 + 12345 * 48
    for y0 in (0, far, -far):
        f = _pl((96, 48, 0.5, 0, 1, 1), y0=y0, w=300, h=96)
        pos = {_joint(f[2, y], 96) for y in range(96)}
        d = {_circ(x, min(pos), 96) for x in pos}
        assert len(pos) <= 4 and max(d) in (47, 48, 49), (y0, pos)
