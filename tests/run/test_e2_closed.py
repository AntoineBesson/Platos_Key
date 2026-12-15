"""E2 closed loop: canvases kept across MPC rounds, the MPC hook, accumulated fit canvases."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "active"))
from active_fixtures import frames, tiny_encoder  # noqa: E402

from pkw.active import build_canvas_encoder  # noqa: E402
from pkw.run.e2_closed import (  # noqa: E402
    AccumulatedCanvasEncoder,
    ClosedLoopCanvas,
    acc_donor,
    history_source,
    parse_acc_donor,
)


@pytest.fixture(scope="module")
def enc():
    return tiny_encoder()


def _pair(enc, order="c2f", g=2):
    fresh = build_canvas_encoder(order, g, seed=0, encoder=enc)
    inc = build_canvas_encoder(order, g, seed=0, encoder=enc, incremental=True)
    return ClosedLoopCanvas(inc, fresh), fresh


def test_first_round_is_a_fresh_canvas_and_later_rounds_accumulate(enc):
    cl, fresh = _pair(enc)
    a, b = frames(2, seed=0), frames(2, seed=1)
    cl.reset()
    cl.observe_round(a)
    za = cl.encode(a, [-1])[-1].tokens
    ref = build_canvas_encoder("c2f", 2, seed=0, encoder=enc).encode(a, [-1])[-1].tokens
    assert torch.allclose(za, ref, atol=1e-6)  # round 1 = open-loop canvas at t = g
    cl.observe_round(b)
    zb = cl.encode(b, [-1])[-1].tokens
    fb = build_canvas_encoder("c2f", 2, seed=0, encoder=enc).encode(b, [-1])[-1].tokens
    assert not torch.allclose(zb, fb, atol=1e-4)  # holds glimpses of a too
    assert cl.inc.canvas.t == 4 and cl.n_hits == 4 and cl.n_fresh == 0
    # an unseen frame (the goal) gets a fresh canvas
    goal = frames(1, seed=7)
    zg = cl.encode(goal, [-1])[-1].tokens
    assert torch.allclose(zg, fresh.encode(goal, [-1])[-1].tokens, atol=1e-6)
    assert cl.n_fresh == 1
    s = cl.summary()
    assert [r["glimpses"] for r in s["rounds"]] == [2, 4]
    cl.reset()
    assert not cl.table and cl.inc.canvas.t == 0


def test_mixed_batches_keep_row_order(enc):
    cl, _ = _pair(enc)
    a = frames(2, seed=0)
    cl.reset()
    cl.observe_round(a)
    za = cl.encode(a, [-1])[-1].tokens
    g = frames(1, seed=5)
    z = cl.encode(torch.cat([a[1:], g, a[:1]]), [-1])[-1].tokens
    assert torch.equal(z[0], za[1]) and torch.equal(z[2], za[0])


class _Evaluator:
    frameskip = 1

    def __init__(self, n, rounds_to_success):
        self.n, self.calls, self.k = n, 0, rounds_to_success

    def get_init_cond(self):
        return self.obs(0), None

    def assign_init_cond(self, obs_0, state_0):
        pass

    def obs(self, i):
        g = np.random.default_rng(i)
        return {
            "visual": g.integers(0, 256, (self.n, 1, 64, 64, 3), dtype=np.uint8),
            "proprio": np.zeros((self.n, 1, 4), dtype=np.float32),
        }

    def eval_actions(self, actions, action_len=None, filename=None, save_video=False):
        self.calls += 1
        succ = np.full(self.n, self.calls >= self.k)
        o = self.obs(self.calls)
        return {"success_rate": float(succ.mean())}, succ, o, np.zeros((self.n, 2, 3))


class _Pre:
    def transform_obs(self, obs):
        v = torch.tensor(obs["visual"]).permute(0, 1, 4, 2, 3).float() / 255.0
        return {"visual": v * 2 - 1, "proprio": torch.tensor(obs["proprio"])}

    def normalize_actions(self, a):
        return a


def test_hook_feeds_every_mpc_round_to_the_canvas():
    """The real MPCPlanner loop from the submodule, with stand-in CEM, env and evaluator."""
    from pkw.wm.dinowm import setup

    try:
        setup(hub=False)
        import planning.mpc as mpc
    except Exception as e:  # pragma: no cover
        pytest.skip(f"DINO-WM planning not importable: {e}")
    from pkw.run.e2_closed import closed_loop_hook
    from pkw.wm.adapter import to_uint8_frames

    seen = []

    class Canvas:
        def reset(self):
            seen.append("reset")

        def observe_round(self, f):
            seen.append(f)

    class Sub:
        def plan(self, obs_0, obs_g, actions=None):
            return torch.zeros(3, 4, 2), None

    p = object.__new__(mpc.MPCPlanner)
    ev = _Evaluator(3, rounds_to_success=3)
    p.__dict__.update(
        max_iter=5,
        n_taken_actions=1,
        iter=0,
        planned_actions=[],
        evaluator=ev,
        preprocessor=_Pre(),
        sub_planner=Sub(),
        logging_prefix="mpc",
        device=torch.device("cpu"),
        wandb_run=type("W", (), {"log": lambda *a, **k: None})(),
    )
    p.dump_logs = lambda logs: None
    obs0 = ev.obs(0)
    canvas = Canvas()
    with closed_loop_hook(canvas):
        p.plan(obs0, obs0)
    assert seen[0] == "reset" and len(seen) == 1 + 3  # one round per MPC iteration
    want0 = to_uint8_frames(_Pre().transform_obs(obs0)["visual"][:, -1])
    assert torch.equal(seen[1], want0)
    want1 = to_uint8_frames(_Pre().transform_obs(ev.obs(1))["visual"][:, -1])
    assert torch.equal(seen[2], want1)  # round 2 observes the frame the env reached
    assert "plan" not in p.sub_planner.__dict__  # hook removed
    assert mpc.MPCPlanner.plan.__name__ == "plan" and mpc.MPCPlanner.plan is not None


def test_accumulated_canvases_cycle_round_counts(enc):
    inner = build_canvas_encoder("c2f", 1, seed=0, encoder=enc, incremental=True)
    acc = AccumulatedCanvasEncoder(inner, 1, rounds=3)
    assert acc.model_id == acc_donor("c2f", 1) and parse_acc_donor(acc.model_id) == ("c2f", 1)
    hist = torch.stack([frames(3, seed=s) for s in range(3)], 1)  # [3 items, 3 rounds, ...]
    z = acc.encode(hist, [-1])[-1].tokens
    # item 0: r = 0 -> one glimpse of its last frame only
    one = build_canvas_encoder("c2f", 1, seed=0, encoder=enc).encode(hist[:1, -1], [-1])[-1]
    assert torch.allclose(z[0], one.tokens[0], atol=1e-6)
    # item 2: r = 2 -> all three frames, one glimpse each, in order
    ref = build_canvas_encoder("c2f", 1, seed=0, encoder=enc, incremental=True)
    for j in range(3):
        last = ref.encode(hist[2:3, j], [-1])[-1]
    assert torch.allclose(z[2], last.tokens[0], atol=1e-6)
    assert not torch.allclose(z[2], z[0], atol=1e-4)


def test_history_source_spaces_frames_one_round_apart():
    calls = []

    def src(e, ts):
        calls.append(list(ts))
        return torch.tensor(ts).reshape(-1, 1, 1, 1).expand(-1, 3, 2, 2).to(torch.uint8)

    fn = history_source(src, [50, 25, 0])
    out = fn(0, [10, 60])
    assert out.shape == (2, 3, 3, 2, 2)
    assert out[:, :, 0, 0, 0].tolist() == [[0, 0, 10], [10, 35, 60]]
    assert len(calls) == 1  # one decode per episode call
