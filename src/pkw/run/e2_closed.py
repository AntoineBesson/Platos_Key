"""E2 closed loop: the CanViT canvas is kept across MPC replanning rounds (paper 4.5).

DINO-WM's MPC (``planning.mpc.MPCPlanner``) replans from the current observation of each env up
to 5 times (E0's cap). In the closed-loop variant, each round adds ``g`` glimpses of the current
observation to that env's canvas instead of building a new one, so after round k the canvas holds
``g (k + 1)`` glimpses of k + 1 different frames.

How it is wired, without editing DINO-WM:

- ``ClosedLoopCanvas`` is the donor ``Encoder`` the ``SwappedEncoder`` wraps. It owns an
  incremental ``GlimpseEncoder`` (one canvas per env, batch = n_evals) and a fresh one.
- ``closed_loop_hook`` patches ``MPCPlanner.plan`` for the duration of a run: right before each
  call to the sub-planner (CEM) it hands the current observation of every env, in env order, to
  ``ClosedLoopCanvas.observe_round``, which adds the glimpses and stores the canvas under the
  frame's bytes (uint8 RGB, as ``SwappedEncoder`` produces them).
- When the planner encodes an image (CEM's start, the evaluator's world-model rollouts), the
  canvas stored for that frame is returned. Any other image (the goal, the evaluator's logging
  encodes of executed frames) gets a fresh canvas of ``goal_glimpses`` glimpses. The goal is
  encoded fresh on purpose (paper 4.5): it is a target, not something the agent has looked at.

Maps (``map_fit``):

- ``per_t``: the open-loop E2 map fitted on fresh canvases after ``g`` glimpses (``canvas_donor``);
- ``accumulated``: a map fitted on canvases built like the closed loop's on fit-split
  trajectories (``AccumulatedCanvasEncoder``, donor ``canvit_acc_{order}_g{g}``): for each fit
  frame, r in 0..4 earlier frames spaced by one MPC round (``n_taken_actions * frameskip`` = 25
  env steps on PushT and Wall) each get ``g`` glimpses, then the frame itself does; the canvas is
  paired with the recipient tokens of that last frame. r cycles over the frames, so every round
  count is equally represented.

The choice between the two is made on the planning-val seeds (``PLANNING_VAL_SEEDS``) before any
evaluation episode is planned (phase ``closed_val`` of configs/exp/e2_glimpse.yaml).
"""

from __future__ import annotations

import hashlib
import re
from contextlib import contextmanager

import torch
from torch import Tensor

from pkw.types import TokenGrid

MPC_ROUND_STEPS = 25  # n_taken_actions (5) * frameskip (5) env steps, PushT and Wall plan configs
MAX_ROUNDS = 5  # E0's MPC cap
ACC_DONOR = re.compile(r"^canvit_acc_(c2f|eg_c2f|random)_g(\d+)$")


def acc_donor(order: str, g: int) -> str:
    return f"canvit_acc_{order}_g{int(g)}"


def parse_acc_donor(name: str) -> tuple[str, int] | None:
    m = ACC_DONOR.match(name)
    return (m.group(1), int(m.group(2))) if m else None


def frame_key(frame: Tensor) -> bytes:
    """Content key of one uint8 [3, H, W] frame."""
    return hashlib.sha1(frame.detach().to("cpu").contiguous().numpy().tobytes()).digest()


class ClosedLoopCanvas:
    """Donor ``Encoder`` for closed-loop E2 (see module docstring)."""

    def __init__(self, incremental, fresh):
        if not incremental.incremental or fresh.incremental:
            raise ValueError("pass an incremental and a fresh GlimpseEncoder")
        self.inc, self.fresh = incremental, fresh
        self.model_id, self.dim, self.grid = incremental.model_id, incremental.dim, incremental.grid
        self.name = f"closed:{incremental.name}:goal{fresh.n_glimpses}"
        self.table: dict[bytes, Tensor] = {}
        self.rounds: list[dict] = []  # one entry per observe_round, over the whole run
        self.n_hits = 0
        self.n_fresh = 0
        self._round = 0
        self.pixels_seen = None
        self.coverage = None

    def reset(self) -> None:
        """New episode batch: empty canvases and lookup table."""
        self.inc.reset()
        self.table.clear()
        self._round = 0

    @torch.no_grad()
    def observe_round(self, frames: Tensor) -> None:
        """Add ``g`` glimpses of each env's current frame ([n_envs, 3, H, W] uint8)."""
        g = self.inc.encode(frames, [-1])[-1]
        for b in range(frames.shape[0]):
            self.table[frame_key(frames[b])] = g.tokens[b].detach()
        self._round += 1
        self.rounds.append(
            {
                "round": self._round,
                "glimpses": self.inc.canvas.t,
                "pixels_seen": float(self.inc.pixels_seen.float().mean()),
                "coverage": float(self.inc.coverage.float().mean()),
            }
        )

    @torch.no_grad()
    def encode(self, frames: Tensor, layers: list[int]) -> dict[int, TokenGrid]:
        if layers != [-1]:
            raise ValueError("the canvas has one layer (-1)")
        keys = [frame_key(f) for f in frames]
        miss = [i for i, k in enumerate(keys) if k not in self.table]
        fresh = None
        if miss:
            fresh = self.fresh.encode(frames[miss], [-1])[-1].tokens
            self.n_fresh += len(miss)
            self.pixels_seen, self.coverage = self.fresh.pixels_seen, self.fresh.coverage
        rows, j = [], 0
        for k in keys:
            if k in self.table:
                rows.append(self.table[k])
                self.n_hits += 1
            else:
                rows.append(fresh[j])
                j += 1
        dev = rows[0].device
        tokens = torch.stack([r.to(dev) for r in rows])
        return {-1: TokenGrid(tokens=tokens, cls=None, model_id=self.model_id, layer=-1)}

    def summary(self) -> dict:
        per_round: dict[int, list[dict]] = {}
        for r in self.rounds:
            per_round.setdefault(r["round"], []).append(r)

        def mean(xs, k):
            return sum(x[k] for x in xs) / len(xs)

        return {
            "n_canvas_hits": self.n_hits,
            "n_fresh_encodes": self.n_fresh,
            "rounds": [
                {
                    "round": k,
                    "n_batches": len(v),
                    "glimpses": mean(v, "glimpses"),
                    "pixels_seen": mean(v, "pixels_seen"),
                    "coverage": mean(v, "coverage"),
                }
                for k, v in sorted(per_round.items())
            ],
        }


@contextmanager
def closed_loop_hook(donor: ClosedLoopCanvas):
    """Feed each MPC round's current observations to ``donor`` (see module docstring)."""
    import planning.mpc as mpc

    from pkw.wm.adapter import to_uint8_frames

    orig = mpc.MPCPlanner.plan

    def plan(self, obs_0, obs_g, actions=None):
        donor.reset()
        sub_plan = self.sub_planner.plan

        def hooked(obs_0, obs_g, actions=None):
            v = self.preprocessor.transform_obs(obs_0)["visual"][:, -1]
            donor.observe_round(to_uint8_frames(v.to(self.device)))
            return sub_plan(obs_0=obs_0, obs_g=obs_g, actions=actions)

        self.sub_planner.plan = hooked
        try:
            return orig(self, obs_0, obs_g, actions)
        finally:
            del self.sub_planner.plan  # back to the class method

    mpc.MPCPlanner.plan = plan
    try:
        yield donor
    finally:
        mpc.MPCPlanner.plan = orig


# -- fit-split canvases for the accumulated map ----------------------------------------------


class AccumulatedCanvasEncoder:
    """Caches canvases built like the closed loop's (``map_fit: accumulated``).

    ``encode`` takes [B, R, 3, H, W] uint8, R = ``MAX_ROUNDS`` frames per item, oldest first and
    one MPC round apart, the last being the frame to pair with the recipient. Item number n (over
    the whole cache, in order) uses its last ``n % R + 1`` frames, ``g`` glimpses each.
    """

    def __init__(self, glimpse_encoder, g: int, rounds: int = MAX_ROUNDS):
        if not glimpse_encoder.incremental:
            raise ValueError("needs an incremental GlimpseEncoder")
        self.inner, self.g, self.rounds = glimpse_encoder, int(g), int(rounds)
        order = glimpse_encoder.canvas.order_name
        self.model_id = acc_donor(order, g)
        self.dim, self.grid = glimpse_encoder.dim, glimpse_encoder.grid
        self.depth = 0
        self.history_offsets = [k * MPC_ROUND_STEPS for k in range(rounds - 1, -1, -1)]
        self._n = 0

    @torch.no_grad()
    def encode(self, frames: Tensor, layers: list[int]) -> dict[int, TokenGrid]:
        if frames.ndim != 5 or frames.shape[1] != self.rounds:
            raise ValueError(f"expected [B, {self.rounds}, 3, H, W] frame histories")
        b = frames.shape[0]
        r = [(self._n + i) % self.rounds for i in range(b)]
        self._n += b
        out: list[Tensor | None] = [None] * b
        for used in sorted(set(r)):
            idx = [i for i in range(b) if r[i] == used]
            self.inner.reset()
            g = None
            for j in range(self.rounds - 1 - used, self.rounds):
                g = self.inner.encode(frames[idx, j], [-1])[-1]
            for k, i in enumerate(idx):
                out[i] = g.tokens[k]
        tokens = torch.stack(out)
        return {-1: TokenGrid(tokens=tokens, cls=None, model_id=self.model_id, layer=-1)}


def history_source(source, offsets: list[int]):
    """Frame source for ``AccumulatedCanvasEncoder``: (episode, ts) -> [len(ts), R, 3, H, W],
    frames at t - offset (clipped at 0), one decode per call."""

    def fn(episode: int, ts):
        ts = [int(t) for t in ts]
        need = sorted({max(0, t - o) for t in ts for o in offsets})
        fr = source(episode, need)
        pos = {t: i for i, t in enumerate(need)}
        return torch.stack([fr[[pos[max(0, t - o)] for o in offsets]] for t in ts])

    return fn
