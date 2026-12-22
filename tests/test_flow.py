"""Flow inputs (directional noise, lines, contour bands): crop-exact at any distance, seamless and deterministic
regions, the identity case equal to the plain noise, and the direction following the training augmentation."""
import math

import numpy as np
import pytest
import torch

from texsynth.flow import N_FLOW, coarse_levels, flow_field, flow_matrix, flow_params_for, measure_flow, transform_flow
from texsynth.model import GenConfig, Generator
from texsynth.noise import N_PL, build_input
from texsynth.region import generate_region_float, stage_inputs

TOL = 1e-5
OFFSETS = (0, 10**6 + 7, 2**40 - 13, -2**39 + 5)
FLOWS = ((0.0, 1.0, 1, 1, 1.0), (math.radians(93), 6.0, 1, 0, 1.0), (math.radians(30), 3.0, 0, 1, 1.7),
         (2.5, 1.8, 1, 1, 0.6))


def test_identity_direction_equals_plain_noise():
    coarse = ((2, 3), (4, 3), (16, 2), (64, 2))
    for o in OFFSETS:
        a = build_input(2, coarse, 7, o, -o + 3, 50, 40)
        b = build_input(2, coarse, 7, o, -o + 3, 50, 40, flow=(0.0, 1.0, 0, 0, 1.0), flow_dir=True)
        assert torch.equal(a, b), o
    assert flow_matrix(0.0, 1.0) == ((64, 0), (0, 64))


def test_flow_fields_are_crops_of_larger_windows():
    for p in FLOWS:
        for step in (4, 2, 1):
            for o in OFFSETS:
                big = flow_field(5, o - 40, o + 11, 120, 90, p, step=step)
                sub = flow_field(5, o - 13, o + 40, 61, 47, p, step=step)
                assert (big[:, 29:76, 27:88] - sub).abs().max().item() < TOL, (p, step, o)
                assert torch.isfinite(big).all()
        dirn = coarse_levels(5, ((4, 2), (16, 2)), 2**40 - 70, 11, 120, 90, p[0], p[1])
        sub = coarse_levels(5, ((4, 2), (16, 2)), 2**40 - 43, 40, 61, 47, p[0], p[1])
        for x, y in zip(dirn, sub):
            assert (x[:, 29:76, 27:88] - y).abs().max().item() < TOL


def test_switches_and_values():
    off = flow_field(5, 0, 0, 40, 30, (0.3, 2.0, 0, 0, 1.0))
    assert off.shape == (N_FLOW, 30, 40) and not off.any()
    lines = flow_field(5, 0, 0, 200, 200, (0.3, 2.0, 1, 0, 1.0), step=1)
    assert lines[:4].abs().sum() > 0 and not lines[4:].any()
    assert lines[1].max() > 0.9 and lines[1].mean() < 0.3              # thin lines, mostly background
    bands = flow_field(5, 0, 0, 200, 200, (0.3, 2.0, 0, 1, 1.0), step=1)
    assert not bands[:4].any() and torch.allclose(bands[4] ** 2 + bands[5] ** 2, torch.ones(200, 200), atol=1e-5)


def test_stretched_noise_points_along_theta():
    """The measured direction of the stretched noise is the requested one."""
    for deg in (0, 35, 90, 140):
        z = coarse_levels(3, ((8, 1),), 0, 0, 512, 512, math.radians(deg), 5.0)[0][0].numpy()
        t, r = measure_flow(z, radius=64)
        d = abs((math.degrees(t) - deg + 90) % 180 - 90)
        assert d < 8 and r > 2.0, (deg, math.degrees(t), r)


def test_direction_follows_rotation_and_flip():
    """transform_flow predicts the direction measured after torch.rot90(x, k, (H, W)) and a left-right flip."""
    z = coarse_levels(3, ((8, 1),), 0, 0, 512, 512, math.radians(25), 5.0)[0]
    p = (math.radians(25), 5.0, 0, 0, 1.0)
    for k in range(4):
        for flip in (False, True):
            x = torch.rot90(z, k, (1, 2))
            if flip:
                x = x.flip(2)
            t, _ = measure_flow(x[0].numpy(), radius=64)
            want = transform_flow(p, k, flip)[0]
            assert abs((math.degrees(t - want) + 90) % 180 - 90) < 8, (k, flip)


def _flow_model(**kw):
    torch.manual_seed(0)
    cfg = GenConfig(n_textures=1, embed_dim=16, widths=(24, 16, 12), coarse=((4, 3), (16, 2)), noise_stages=2, **kw)
    m = Generator(cfg).eval()
    for p in m.parameters():
        p.data += 0.05 * torch.randn_like(p)                          # make sure every input reaches the output
    return m


@pytest.mark.parametrize("kw", [dict(flow=True), dict(flow_dir=True), dict(flow=True, flow_dir=True)])
def test_regions_with_flow_inputs_are_seamless_and_deterministic(kw):
    m = _flow_model(**kw)
    code = torch.randn(16)
    for p in FLOWS[:3]:
        for o in (0, 10**6 + 7, 2**50 + 3, -2**48 + 5):
            a = generate_region_float(m, 5, o + 3, o - 5, 150, 120, code=code, flow_params=p)
            b = generate_region_float(m, 5, o + 60, o + 31, 160, 130, code=code, flow_params=p)
            pa, pb = a[:, 36:115, 57:150], b[:, :79, :93]
            assert pa.shape == pb.shape and (pa - pb).abs().max().item() < TOL, (p, o)
            again = generate_region_float(m, 5, o + 3, o - 5, 150, 120, code=code, flow_params=p)
            assert torch.equal(a, again)
    with pytest.raises(ValueError):
        generate_region_float(m, 5, 0, 0, 32, 32, code=code)


def test_flow_inputs_change_the_output():
    m = _flow_model(flow=True, flow_dir=True)
    code = torch.randn(16)
    a = generate_region_float(m, 5, 0, 0, 64, 64, code=code, flow_params=(0.0, 1.0, 0, 0, 1.0))
    for p in ((0.0, 4.0, 0, 0, 1.0), (0.0, 1.0, 1, 0, 1.0), (0.0, 1.0, 0, 1, 1.0)):
        assert (a - generate_region_float(m, 5, 0, 0, 64, 64, code=code, flow_params=p)).abs().max() > 1e-4, p
    ax0, ax1 = m.in_range(0, 64)
    st = stage_inputs(m, 5, ax0, ax0, ax1, ax1, flow=(0.0, 1.0, 1, 1, 1.0))
    assert len(st) == 2 and st[0].shape[0] == 2 + N_FLOW


@pytest.mark.parametrize("kw", [dict(flow_dir=True), dict(), dict(plattice=True, plattice_stages=True)])
def test_fine_noise_switch(kw):
    """The optional sixth flow param scales the per-stage white noise: 1 is the 5-param output bit for bit, 0 removes
    it (stage noise channels all zero), and regions stay seamless and deterministic at far offsets with it off.
    Also on models without flow inputs (`--no-fine` without `--flow-dir`), where only the 6th element acts."""
    with torch.random.fork_rng():                                     # leave the global random state as it was
        _fine_noise_switch(kw)


def _fine_noise_switch(kw):
    m = _flow_model(**kw)
    code = torch.randn(16)
    lat = dict(lattice_params=(37.0, 23.0, 0.5, 0, 1.0, 1.0)) if kw.get("plattice") else {}
    p5, on, off = (0.3, 3.0, 0, 0, 1.0), (0.3, 3.0, 0, 0, 1.0, 1.0), (0.3, 3.0, 0, 0, 1.0, 0.0)
    a = generate_region_float(m, 5, 7, -3, 64, 64, code=code, flow_params=p5, **lat)
    assert torch.equal(a, generate_region_float(m, 5, 7, -3, 64, 64, code=code, flow_params=on, **lat))
    assert (a - generate_region_float(m, 5, 7, -3, 64, 64, code=code, flow_params=off, **lat)).abs().max() > 1e-4
    if not kw.get("flow_dir"):                                        # no flow inputs: 5 params = no params
        assert torch.equal(a, generate_region_float(m, 5, 7, -3, 64, 64, code=code, **lat))
    ax0, ax1 = m.in_range(0, 64)
    nl = N_PL if kw.get("plattice_stages") else 0                      # stage lattice channels come first
    lp = lat.get("lattice_params")
    assert all(t[nl:nl + 2].abs().max() == 0 for t in stage_inputs(m, 5, ax0, ax0, ax1, ax1, lp, flow=off))
    assert all(t[nl:nl + 2].abs().max() > 0 for t in stage_inputs(m, 5, ax0, ax0, ax1, ax1, lp, flow=on))
    assert transform_flow(off, 1, True, 2.0)[5] == 0.0 and len(transform_flow(p5, 1, True, 2.0)) == 5
    for o in (0, 10**6 + 7, 2**50 + 3, -2**48 + 5):
        a = generate_region_float(m, 5, o + 3, o - 5, 150, 120, code=code, flow_params=off, **lat)
        b = generate_region_float(m, 5, o + 60, o + 31, 160, 130, code=code, flow_params=off, **lat)
        pa, pb = a[:, 36:115, 57:150], b[:, :79, :93]
        assert (pa - pb).abs().max().item() < TOL, o
        assert torch.equal(a, generate_region_float(m, 5, o + 3, o - 5, 150, 120, code=code, flow_params=off, **lat))


def test_flow_params_for_keeps_the_fine_switch_without_flow_inputs():
    """A model without flow inputs renders a --no-fine texture with its stored 6-param tuple, others with None."""
    m = _flow_model()
    stored = {"pine": (0.0, 1.0, 0, 0, 1.0, 0.0), "osb": (0.0, 1.0, 0, 0, 1.0)}
    assert flow_params_for(m, stored, "pine") == stored["pine"]
    assert flow_params_for(m, stored, "osb") is None and flow_params_for(m, stored, "soil") is None
    assert flow_params_for(m, None, "pine") is None
    assert flow_params_for(_flow_model(flow_dir=True), stored, "osb") == stored["osb"]
