"""How a blow breaks a wall: the simulation, what the network is told about it, and the network itself."""
import torch

from texsynth import panel, panelnet

N = 48


def wall(joint=0.15, push=6.0, thick=4.0):
    """A wall held along its rim, with weak upright joints every 8 points, struck in the middle."""
    solid = torch.ones(1, N, N, dtype=torch.bool)
    held = torch.zeros_like(solid)
    held[:, 0] = held[:, -1] = True
    held[:, :, 0] = held[:, :, -1] = True
    jx = torch.ones(1, N, N)
    jx[:, :, 7::8] = joint
    one = torch.ones(1)
    strengths = panel.beam_strengths(torch.full((1, N, N), 0.05), jx, torch.ones(1, N, N), one, one, one)
    c = torch.arange(N) - N // 2 + 0.5
    blow = push * panel.footprint(torch.zeros(1, dtype=torch.long), c[None, None, :], c[None, :, None], torch.zeros(1), 0.4 * thick * one)
    return dict(solid=solid, held=held, strengths=strengths, push=blow, thick=thick * one)


def struck(w, steps=300):
    return panel.strike(w["solid"], w["held"], w["strengths"], w["push"], w["thick"], steps=steps)


def test_a_wall_nobody_strikes_stays_whole():
    broken, speed, moved = struck(wall(push=0.0), steps=60)
    assert not any(b.any() for b in broken)
    assert speed.abs().max() == 0 and moved.abs().max() == 0


def test_a_harder_blow_breaks_more_and_what_is_held_stays():
    counts = []
    for push in (0.02, 1.0, 6.0):
        w = wall(push=push)
        broken, speed, moved = struck(w)
        counts.append(sum(int(b.sum()) for b in broken))
        assert torch.isfinite(speed).all()
        assert moved[w["held"]].abs().max() == 0
    assert counts[0] == 0 and counts[0] < counts[1] < counts[2]


def test_cracks_run_along_the_joints():
    broken, _, _ = struck(wall(push=1.0))
    across = broken[0][0].float().sum(0)                 # beams to the right-hand neighbour, by column
    joints = torch.zeros(N, dtype=torch.bool)
    joints[7::8] = True
    assert across[joints].mean() > 4 * across[~joints].mean()


def test_what_the_network_reads_and_learns_is_in_range():
    gen = torch.Generator().manual_seed(3)
    for kind in panel.KINDS:
        p = panel.random_panels(2, "cpu", gen, kind=kind)
        x = panel.features(p)
        assert x.shape == (2, panelnet.N_IN, panel.SIZE // 2, panel.SIZE // 2) and torch.isfinite(x).all()
        cells = p["solid"].reshape(2, panel.SIZE // 2, 2, panel.SIZE // 2, 2).float().mean((2, 4))
        assert set(cells.unique().tolist()) <= {0.0, 1.0}                     # the game's cells are whole or empty
        assert not (p["held"] & ~p["solid"]).any()
    broken, speed, _ = panel.strike(p["solid"], p["held"], p["strengths"], p["push"], p["thick"], steps=40)
    y = panel.targets(p, broken, speed)
    assert y[:, :2].min() >= 0 and y[:, :2].max() <= 1 and y[:, 2].abs().max() <= 4


def test_a_groove_in_the_height_map_is_a_joint():
    h = torch.full((1, 320, 320), 0.7)
    h[:, 155:165] = 0.2                                                       # one lying joint, 2 cm wide
    right, down = panel.joint_share(h)
    assert down[0, 15:17].max() > 0.9 and right.max() < 0.7                    # the mortar itself is a little weak the other way too
    assert down[0, :13].max() < 0.05 and down[0, 19:].max() < 0.05 and right[0, :14].max() < 0.05


def test_the_network_survives_saving(tmp_path):
    torch.manual_seed(2)
    net = panelnet.PanelNet((4, 6, 8)).eval()
    torch.nn.init.normal_(net.out.weight)
    x = torch.randn(2, panelnet.N_IN, panelnet.PATCH, panelnet.PATCH)
    panelnet.save(tmp_path / "net.pt", net)
    again = panelnet.load(tmp_path / "net.pt")
    assert net(x).shape == (2, panelnet.N_OUT, panelnet.PATCH, panelnet.PATCH)
    assert torch.equal(net(x), again(x))
