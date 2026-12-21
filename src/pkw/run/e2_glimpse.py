"""E2: plan from a CanViT canvas built from t glimpses, rotated into DINOv2 space (RQ4).

    uv run python -m pkw.run.e2_glimpse --task pusht --order c2f --n-glimpses 4 \
        --ckpt-base $CKPT --data-dir $DATASET_DIR --seed 99 --n-evals 5 [--map procrustes]

The donor is S4's ``pkw.active.build_canvas_encoder(order, n_glimpses)``; its canvas lives in the
space of S1's CanViT donor (one full-scene glimpse equals it), so the map is the E1 CanViT map
``results/maps/{task}/canvit_L-1_{map}.pt`` (fit split, hyperparameters on val), reused as is.
Planning is E1's (``pkw.run.e1_plan``): same plan configs, seeds and episodes.

Mode ``fresh`` (this runner): every image the planner encodes (start, goal, each MPC
re-observation) gets a new canvas from ``n_glimpses`` glimpses. ``metrics.json`` adds the mean
``pixels_seen`` (resolution-weighted, S4) and ``coverage`` (plain area) over those encodes, the
x axes of the success vs pixels curve.

Mode ``incremental`` (closed loop, ``--planner mpc_cem``): the canvas of each env is kept across
MPC rounds and gets ``n_glimpses`` more glimpses of the current observation per round; the goal
gets a fresh canvas of ``n_glimpses`` glimpses (``pkw.run.e2_closed``). ``--map-fit`` is then
``per_t`` (the open-loop map at ``n_glimpses``) or ``accumulated`` (fitted on closed-loop-like
canvases of fit-split trajectories), chosen on the planning-val seeds.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from pkw.run.common import TASKS, guard_test_once, job_key, make_run_dir
from pkw.run.e1_plan import plan_overrides  # noqa: F401  (same planning settings as E1)
from pkw.run.e1_plan import run as plan_run

ORDERS = ("c2f", "eg_c2f", "random")


class PixelsRecorder:
    """Wraps a glimpse encoder: same Encoder interface, logs pixels_seen and coverage per call."""

    def __init__(self, inner):
        self.inner = inner
        self.model_id, self.dim = inner.model_id, inner.dim
        self.grid = getattr(inner, "grid", None)
        self.calls: list[dict] = []

    def encode(self, frames, layers):
        out = self.inner.encode(frames, layers)
        ps, cov = getattr(self.inner, "pixels_seen", None), getattr(self.inner, "coverage", None)
        self.calls.append(
            {
                "batch": int(frames.shape[0]),
                "pixels_seen": float(torch.as_tensor(ps).float().mean())
                if ps is not None
                else None,
                "coverage": float(torch.as_tensor(cov).float().mean()) if cov is not None else None,
            }
        )
        return out

    def summary(self) -> dict:
        def mean(k):
            # Weighted by frames per call (audit BUG-02): a batch-1 start encode and a batch-5
            # goal encode then count each frame once, not each call once.
            v = [(c[k], c["batch"]) for c in self.calls if c[k] is not None]
            n = sum(b for _, b in v)
            return sum(x * b for x, b in v) / n if n else None

        return {
            "n_encode_calls": len(self.calls),
            "pixels_seen": mean("pixels_seen"),
            "coverage": mean("coverage"),
        }


def glimpse_job(
    task,
    order,
    n_glimpses,
    map_name,
    planner,
    seed,
    n_evals,
    glimpse_seed=0,
    mode="fresh",
    map_fit="t1",
) -> dict:
    """map_fit: "t1" maps every canvas with the map fitted on one full-scene glimpse (S1's
    CanViT donor); "per_t" uses a map fitted on canvases after the same number of glimpses."""
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}")
    if mode not in ("fresh", "incremental"):
        raise ValueError("mode must be fresh or incremental")
    if mode == "incremental" and planner != "mpc_cem":
        raise ValueError("the closed-loop (incremental) canvas needs --planner mpc_cem")
    if map_fit == "from_closed_val":
        raise ValueError(
            "set map_fit in configs/exp/e2_glimpse.yaml (phase closed) to the map chosen on "
            "planning val (phase closed_val) before running the closed-loop evaluation"
        )
    if map_fit not in ("t1", "per_t", "accumulated"):
        raise ValueError("map_fit must be t1, per_t or accumulated")
    if map_fit == "accumulated" and mode != "incremental":
        raise ValueError("the accumulated map is for the closed loop only")
    job = {
        "exp": "e2_glimpse",
        "task": task,
        "donor": "canvit",
        "layer": -1,
        "map": map_name,
        "order": order,
        "n_glimpses": int(n_glimpses),
        "glimpse_seed": int(glimpse_seed),
        "mode": mode,
        "planner": planner,
        "seed": int(seed),
        "n_evals": int(n_evals),
    }
    # Only when it changes the map (one glimpse is S1's CanViT donor either way), so the keys
    # of the t1 runs stay unchanged and a per-t sweep reuses them.
    from pkw.run.common import canvas_donor

    if map_fit == "per_t" and canvas_donor(order, n_glimpses) != "canvit":
        job["map_fit"] = "per_t"
    if map_fit == "accumulated":
        job["map_fit"] = "accumulated"
    # Audit BUG-02 (17 Dec 2026): random and C2F viewpoints are now drawn per frame. Their key
    # changes so the S5 runs (one shared draw per call) are not taken for these; the full-scene
    # first glimpse (C2F t = 1) and EG-C2F are deterministic, so their keys stay.
    from pkw.run.common import RANDOM_VIEWPOINT_ORDERS

    if order in RANDOM_VIEWPOINT_ORDERS and not (order == "c2f" and int(n_glimpses) == 1):
        job["viewpoints"] = "per_frame"
    job["key"] = job_key(job)
    return job


def map_donor(job: dict) -> str:
    """The donor whose cache the job's map is fitted on."""
    from pkw.run.common import canvas_donor

    if job.get("map_fit") == "per_t":
        return canvas_donor(job["order"], job["n_glimpses"])
    if job.get("map_fit") == "accumulated":
        from pkw.run.e2_closed import acc_donor

        return acc_donor(job["order"], job["n_glimpses"])
    return "canvit"


def run(
    job: dict, ckpt_base, out: Path, glimpse_encoder, latent_map, map_meta=None, run_plan=None
) -> dict:
    from pkw.run.common import write_metrics
    from pkw.wm.adapter import SwappedEncoder

    if job.get("mode") == "incremental":
        from pkw.run.e2_closed import closed_loop_hook
        from pkw.wm.dinowm import setup

        setup(hub=False)  # makes DINO-WM's planning package importable for the hook
        sw = SwappedEncoder(glimpse_encoder, latent_map, layer=-1)
        with closed_loop_hook(glimpse_encoder):
            m = plan_run(job, ckpt_base, out, encoder=sw, run_plan=run_plan, map_meta=map_meta)
        summ = glimpse_encoder.summary()
        last = summ["rounds"][-1] if summ["rounds"] else {}
        summ["pixels_seen"], summ["coverage"] = last.get("pixels_seen"), last.get("coverage")
    else:
        rec = PixelsRecorder(glimpse_encoder)
        sw = SwappedEncoder(rec, latent_map, layer=-1)
        m = plan_run(job, ckpt_base, out, encoder=sw, run_plan=run_plan, map_meta=map_meta)
        summ = rec.summary()
    m.update({k: job[k] for k in ("order", "n_glimpses", "glimpse_seed", "mode")})
    if "map_fit" in job:  # per-t map; the summary keeps it apart from the t1-map runs
        m["map_fit"] = job["map_fit"]
    m.update(summ)
    write_metrics(out, m)
    return m


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--task", choices=sorted(TASKS), required=True)
    p.add_argument("--order", choices=ORDERS, required=True)
    p.add_argument("--n-glimpses", type=int, required=True)
    p.add_argument("--map", default="procrustes")
    p.add_argument("--planner", choices=["cem", "mpc_cem"], default="cem")
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--glimpse-seed", type=int, default=0)
    p.add_argument("--map-fit", choices=["t1", "per_t", "accumulated"], default="t1")
    p.add_argument("--mode", choices=["fresh", "incremental"], default="fresh")
    p.add_argument("--n-evals", type=int, default=5)
    p.add_argument("--ckpt-base", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--run-id", default=None)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    os.environ["DATASET_DIR"] = str(Path(a.data_dir).resolve())

    from pkw.active import build_canvas_encoder  # S4
    from pkw.run.maps import get_map

    job = glimpse_job(
        a.task,
        a.order,
        a.n_glimpses,
        a.map,
        a.planner,
        a.seed,
        a.n_evals,
        a.glimpse_seed,
        mode=a.mode,
        map_fit=a.map_fit,
    )
    guard_test_once(job, force=a.force)
    m, meta = get_map(a.task, map_donor(job), -1, a.map)
    enc = build_canvas_encoder(a.order, a.n_glimpses, seed=a.glimpse_seed, device=a.device)
    if a.mode == "incremental":
        from pkw.run.e2_closed import ClosedLoopCanvas

        inc = build_canvas_encoder(
            a.order,
            a.n_glimpses,
            seed=a.glimpse_seed,
            device=a.device,
            incremental=True,
            encoder=enc.canvas.encoder,  # one CanViT model for both canvases
        )
        enc = ClosedLoopCanvas(inc, enc)
    out = make_run_dir({**job, "map_meta": meta}, run_id=a.run_id)
    res = run(job, a.ckpt_base, out, enc, m, map_meta=meta)
    print(
        json.dumps(
            {
                k: res.get(k)
                for k in (
                    "task",
                    "order",
                    "n_glimpses",
                    "success_rate",
                    "n_episodes",
                    "pixels_seen",
                    "coverage",
                )
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
