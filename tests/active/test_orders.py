"""Glimpse orders: known viewpoints, seeding, wrap-around, EG-C2F choice on a synthetic canvas."""

import pytest
import torch

from pkw.active.orders import (
    GlimpseOrder,
    quadtree_level,
    random_viewpoints,
    tile_cell_weights,
)


def _take(order, n, canvas=None):
    out = [order.next(canvas) for _ in range(n)]
    return torch.stack([c for c, _ in out], 1), torch.stack([s for _, s in out], 1)  # [B,n,2],[B,n]


def test_c2f_levels():
    c, s = _take(GlimpseOrder("c2f", batch=3, seed=0), 21)
    assert torch.equal(c[:, 0], torch.zeros(3, 2)) and torch.equal(s[:, 0], torch.ones(3))
    assert torch.allclose(s[:, 1:5], torch.full((3, 4), 0.5))
    assert torch.allclose(s[:, 5:21], torch.full((3, 16), 0.25))
    for level, sl in ((1, slice(1, 5)), (2, slice(5, 21))):
        want = {tuple(t.tolist()) for t in quadtree_level(level)[:, :2]}
        for b in range(3):
            got = [tuple(x.tolist()) for x in c[b, sl]]
            assert len(set(got)) == len(got) and set(got) == want  # every tile exactly once


def test_c2f_wraps_after_max_level():
    c, s = _take(GlimpseOrder("c2f", batch=1, seed=0, max_level=1), 7)
    assert s[0].tolist() == [1.0, 0.5, 0.5, 0.5, 0.5, 1.0, 0.5]


@pytest.mark.parametrize("name", ["c2f", "random", "full_then_random"])
def test_seeded(name):
    a = _take(GlimpseOrder(name, batch=4, seed=7), 12)
    b = _take(GlimpseOrder(name, batch=4, seed=7), 12)
    d = _take(GlimpseOrder(name, batch=4, seed=8), 12)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert not torch.equal(a[0], d[0])


def test_random_distribution():
    g = torch.Generator().manual_seed(0)
    c, s = random_viewpoints(20000, g)
    assert s.min() >= 0.05 and s.max() <= 1.0
    assert ((c.abs() + s.unsqueeze(1)) <= 1 + 1e-6).all()  # every crop inside the scene
    # density of s is 2(1 - s) / (1 - m)^2 on [m, 1]: mean = m + (1 - m) / 3
    assert abs(s.mean().item() - (0.05 + 0.95 / 3)) < 0.01


def test_full_then_random_starts_full():
    c, s = _take(GlimpseOrder("full_then_random", batch=2, seed=0), 3)
    assert torch.equal(s[:, 0], torch.ones(2)) and (s[:, 1:] < 1).all()


def test_tile_weights_power_of_two_match_masks():
    # On an 8 x 8 grid, level-2 tiles cover exactly 2 x 2 cells: weights are 0/1 masks.
    w = tile_cell_weights(quadtree_level(2), 8)
    assert set(w.unique().tolist()) == {0.0, 1.0}
    assert torch.equal(w[0, :2, :2], torch.ones(2, 2)) and w[0].sum() == 4
    assert torch.equal(w[5, 2:4, 2:4], torch.ones(2, 2))  # row 1, col 1


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_tile_weights_partition_14_grid(level):
    w = tile_cell_weights(quadtree_level(level), 14)
    assert torch.allclose(w.sum(0), torch.ones(14, 14), atol=1e-6)  # tiles partition each cell
    assert torch.allclose(w.sum((1, 2)), torch.full((4**level,), 196 / 4**level), atol=1e-4)


def _peaked_logits(hot):
    """Canvas grid -> logits: flat (max entropy) on the cells in ``hot``, peaked elsewhere."""

    def fn(grid):
        b, h, w, _ = grid.shape
        logits = torch.zeros(b, 4, h, w)
        logits[:, 0] = 20.0
        for r, c in hot:
            logits[:, 0, r, c] = 0.0
        return logits

    return fn


def test_eg_c2f_picks_most_uncertain_tile():
    # Uncertain cells in the bottom-right quadrant, then the top-left one.
    hot = [(r, c) for r in range(10, 14) for c in range(10, 14)] + [(0, 0)]
    order = GlimpseOrder("eg_c2f", batch=2, canvas_logits=_peaked_logits(hot), grid=14)
    canvas = torch.zeros(2, 14, 14, 8)
    c, s = _take(order, 5, canvas)
    assert torch.equal(s[:, 0], torch.ones(2))
    assert c[0, 1].tolist() == [0.5, 0.5]  # bottom-right quadrant first
    assert c[0, 2].tolist() == [-0.5, -0.5]  # then top-left
    assert len({tuple(x.tolist()) for x in c[0, 1:5]}) == 4  # each quadrant once


def test_eg_c2f_requires_probe():
    with pytest.raises(ValueError):
        GlimpseOrder("eg_c2f", batch=1)
    with pytest.raises(ValueError):
        GlimpseOrder("spiral", batch=1)
