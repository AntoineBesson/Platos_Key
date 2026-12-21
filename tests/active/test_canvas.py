"""Canvas from t glimpses on tiny random-init CanViT (CPU, no weights)."""

import pytest
import torch
from active_fixtures import GRID, frames, tiny_encoder, tiny_probe

from pkw.active import GlimpseCanvas, build_canvas_encoder
from pkw.types import Encoder, TokenGrid

ORDERS3 = ["c2f", "eg_c2f", "random"]


@pytest.fixture(scope="module")
def enc():
    return tiny_encoder()


def _build(enc, order, n, seed=0, incremental=False):
    probe = tiny_probe(enc.dim) if order == "eg_c2f" else None
    return build_canvas_encoder(
        order, n, seed=seed, incremental=incremental, encoder=enc, probe=probe
    )


@pytest.mark.parametrize("order", ORDERS3)
def test_encoder_protocol_and_grid(enc, order):
    ge = _build(enc, order, 4)
    assert isinstance(ge, Encoder)
    out = ge.encode(frames(b=2), [-1])
    g = out[-1]
    assert isinstance(g, TokenGrid) and g.tokens.shape == (2, *GRID, enc.dim)
    assert g.tokens.dtype == torch.float32 and torch.isfinite(g.tokens).all()
    assert g.model_id == enc.model_id == ge.model_id and ge.dim == enc.dim
    assert ge.pixels_seen.shape == (2,) and ge.coverage.shape == (2,)
    assert len(ge.glimpse_log) == 4


@pytest.mark.parametrize("order", ["c2f", "eg_c2f"])
def test_first_glimpse_matches_s1_donor(enc, order):
    """One full-scene glimpse is S1's CanViT donor (E1's t = 0), so its maps apply."""
    f = frames(b=2)
    ref = enc.encode(f, [-1])[-1].tokens
    got = _build(enc, order, 1).encode(f, [-1])[-1].tokens
    assert torch.equal(got, ref)


def test_teacher_readout_first_glimpse_matches(enc):
    t_enc = tiny_encoder(readout="teacher")
    f = frames(b=2)
    ref = t_enc.encode(f, [-1])[-1]
    got = build_canvas_encoder("c2f", 1, encoder=t_enc).encode(f, [-1])[-1]
    assert torch.equal(got.tokens, ref.tokens) and torch.equal(got.cls, ref.cls)


@pytest.mark.parametrize("order", ORDERS3)
def test_deterministic_per_seed(enc, order):
    f = frames(b=3)
    a = _build(enc, order, 6, seed=3).encode(f, [-1])[-1].tokens
    b = _build(enc, order, 6, seed=3).encode(f, [-1])[-1].tokens
    assert torch.equal(a, b)
    ge = _build(enc, order, 6, seed=3)
    # fresh canvas per call
    assert torch.equal(ge.encode(f, [-1])[-1].tokens, ge.encode(f, [-1])[-1].tokens)
    if order != "eg_c2f":
        c = _build(enc, order, 6, seed=4).encode(f, [-1])[-1].tokens
        assert not torch.equal(a, c)


@pytest.mark.parametrize("order", ORDERS3)
def test_pixels_seen_non_decreasing(enc, order):
    probe = tiny_probe(enc.dim) if order == "eg_c2f" else None
    from pkw.active import probe_logits

    canvas = GlimpseCanvas(enc, order, seed=0, canvas_logits=probe and probe_logits(probe))
    steps = canvas.run(frames(b=3), [0, 1, 2, 4, 8, 16])
    seen = torch.stack([steps[t].pixels_seen for t in sorted(steps)])
    cov = torch.stack([steps[t].coverage for t in sorted(steps)])
    assert (seen[0] == 0).all() and (cov[0] == 0).all()
    assert (seen.diff(dim=0) >= 0).all() and (cov.diff(dim=0) >= 0).all()
    assert (seen <= 1).all() and (cov <= 1).all()
    if order != "random":
        assert (cov[1] == 1).all()  # the first quadtree glimpse is the full scene
        assert (seen[-1] > seen[1]).all()


@pytest.mark.parametrize("order", ORDERS3)
def test_run_prefixes_match_fresh_encodes(enc, order):
    f = frames(b=2)
    probe = tiny_probe(enc.dim) if order == "eg_c2f" else None
    from pkw.active import probe_logits

    canvas = GlimpseCanvas(enc, order, seed=5, canvas_logits=probe and probe_logits(probe))
    steps = canvas.run(f, [1, 2, 4])
    for t in (1, 2, 4):
        fresh = build_canvas_encoder(order, t, seed=5, encoder=enc, probe=probe).encode(f, [-1])
        assert torch.allclose(steps[t].grid.tokens, fresh[-1].tokens, atol=1e-6)


@pytest.mark.parametrize("order", ORDERS3)
def test_incremental_keeps_canvas(enc, order):
    f = frames(b=2)
    inc = _build(enc, order, 2, seed=1, incremental=True)
    inc.encode(f, [-1])
    two_calls = inc.encode(f, [-1])[-1].tokens
    one_call = _build(enc, order, 4, seed=1).encode(f, [-1])[-1].tokens
    assert torch.allclose(two_calls, one_call, atol=1e-6)  # same frame: 2 + 2 glimpses = 4
    assert len(inc.glimpse_log) == 4

    # A new frame continues the order on the kept canvas; coverage restarts for that frame.
    g = frames(b=2, seed=9)
    after = inc.encode(g, [-1])[-1].tokens
    assert not torch.allclose(after, _build(enc, order, 2, seed=1).encode(g, [-1])[-1].tokens)
    assert inc.glimpse_log[-1].frame == 1 and inc.glimpse_log[-1].t == 5
    if order != "random":
        # glimpse 4 is C2F's last quadrant (1/4 of the frame), glimpse 5 a level-2 tile (1/16)
        assert inc.glimpse_log[-2].scales.tolist() == [0.5, 0.5]
        assert inc.glimpse_log[-1].scales.tolist() == [0.25, 0.25]
        assert ((inc.coverage >= 0.25 - 1e-6) & (inc.coverage <= 0.3125 + 1e-6)).all()

    inc.reset()
    assert inc.glimpse_log == [] and inc.pixels_seen is None
    fresh = inc.encode(f, [-1])[-1].tokens
    assert torch.allclose(fresh, _build(enc, order, 2, seed=1).encode(f, [-1])[-1].tokens)
    with pytest.raises(ValueError):
        inc.encode(frames(b=3), [-1])


def test_zero_glimpses_is_init_canvas(enc):
    out = build_canvas_encoder("random", 0, encoder=enc).encode(frames(b=2), [-1])[-1].tokens
    assert torch.equal(out[0], out[1])  # same learned init for every frame


def test_non_square_frames(enc):
    ge = build_canvas_encoder("c2f", 5, encoder=enc)
    ge.encode(frames(b=1, h=240, w=320), [-1])
    assert ge.canvas.coverage.side == 240
    # the 240 px center crop; 120 px quadrants sampled by 32 px glimpses: density (32 / 120)^2
    assert torch.allclose(ge.pixels_seen, torch.tensor([(32 / 120) ** 2]))
    assert torch.allclose(ge.coverage, torch.ones(1))


# -- audit BUG-02 (17 Dec 2026): per-frame viewpoints ------------------------------------------


@pytest.mark.parametrize("order", ["c2f", "random"])
def test_per_frame_viewpoints_do_not_depend_on_batch_or_slot(enc, order):
    """A frame gets the same glimpses alone, in slot 0 or in slot 2 of a batch."""
    x = frames(3, seed=1)
    e = _build(enc, order, 4)
    whole = e.encode(x, [-1])[-1].tokens
    for i in range(3):
        alone = e.encode(x[i : i + 1], [-1])[-1].tokens
        torch.testing.assert_close(alone[0], whole[i], atol=1e-5, rtol=1e-5)
    flipped = e.encode(x.flip(0), [-1])[-1].tokens
    torch.testing.assert_close(flipped.flip(0), whole, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("order", ["c2f", "random"])
def test_per_frame_viewpoints_differ_between_frames(order):
    """Different frames draw different viewpoints (S5's shared draw gave all the same)."""
    from pkw.active.canvas import frame_seeds
    from pkw.active.orders import GlimpseOrder

    x = frames(8, seed=2)
    seeds = frame_seeds(x, 0)
    assert len(set(seeds)) == 8 and frame_seeds(x, 0) == seeds and frame_seeds(x, 1) != seeds
    o = GlimpseOrder(order, 8, sample_seeds=seeds)
    boxes = [torch.cat([c, s[:, None]], 1) for c, s in (o.next() for _ in range(3))]
    rows = {tuple(torch.cat([b[i] for b in boxes]).tolist()) for i in range(8)}
    assert len(rows) > 1
    single = GlimpseOrder(order, 1, sample_seeds=seeds[3:4])
    first = [torch.cat([c, s[:, None]], 1) for c, s in (single.next() for _ in range(3))]
    torch.testing.assert_close(torch.cat([b[0] for b in first]), torch.cat([b[3] for b in boxes]))


def test_shared_viewpoints_keep_the_s5_behaviour(enc):
    """viewpoints='shared' reproduces S5: two different frames encoded alone see the same
    viewpoints; per_frame gives them different ones."""
    from pkw.active import build_canvas_encoder

    x = frames(2, seed=3)

    def boxes(vp, i):
        e = build_canvas_encoder("random", 2, encoder=enc, viewpoints=vp)
        e.encode(x[i : i + 1], [-1])
        return [tuple(r.boxes.flatten().tolist()) for r in e.glimpse_log]

    assert boxes("shared", 0) == boxes("shared", 1)
    assert boxes("per_frame", 0) != boxes("per_frame", 1)
