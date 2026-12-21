"""E1 run 2: closed-loop planning with a swapped encoder (RQ1).

    uv run python -m pkw.run.e1_plan --task pusht --donor dinov3 --map procrustes \
        --ckpt-base $CKPT --data-dir $DATASET_DIR --seed 99 --n-evals 5 [--planner cem]

Same planning as E0 (``pkw.wm.e0``): DINO-WM's own ``planning_main`` with its plan config, the
same seeds and so the same start and goal states, with every observation encoded by
``SwappedEncoder(donor, map)``. Goals are donor-encoded too (docs/DECISIONS.md, S3).

``planner``: ``cem`` is open-loop CEM (``plan.yaml planner=cem``, paper Table 8, E0's open-loop
rows); ``mpc_cem`` is the task's plan config with MPC capped at 5 rounds (E0 decision).
Retention divides by the E0 native success rate of the same task and planner
(``pkw.run.summary``). ``--donor dinov2 --map identity`` reruns the native ceiling;
``--map own_wm`` plans with a DINO-WM trained on the donor's own tokens (control (c),
``pkw.run.donor_wm``), no map involved.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from pkw.run.common import TASKS, guard_test_once, job_key, make_run_dir, write_metrics

# Same as pkw.wm.e0 (S3): goal_source of each task's plan config, reused for open-loop CEM.
GOAL_SOURCE = {"pusht": "dset", "wall": "random_state", "point_maze": "random_state"}
MPC_MAX_ITER = 5


def plan_overrides(job: dict, ckpt_base: str | Path) -> tuple[str, list[str]]:
    """(config_name, Hydra overrides) for one E1 planning job, matching E0's settings."""
    model, _, plan_cfg = TASKS[job["task"]]
    if job.get("map") == "own_wm":  # control (c): a world model trained on the donor's tokens
        from pkw.run.donor_wm import own_wm_model

        model = own_wm_model(job["task"], job["donor"])
    if job["planner"] == "cem":
        config_name = "plan"
        extra = ["planner=cem", f"goal_source={GOAL_SOURCE[job['task']]}"]
    elif job["planner"] == "mpc_cem":
        config_name = plan_cfg
        extra = [f"planner.max_iter={MPC_MAX_ITER}"]
    else:
        raise ValueError(f"planner must be cem or mpc_cem, not {job['planner']!r}")
    return config_name, [
        *extra,
        f"model_name={model}",
        f"ckpt_base_path={Path(ckpt_base).resolve()}",
        f"seed={int(job['seed'])}",
        f"n_evals={int(job['n_evals'])}",
    ]


def plan_job(task, donor, layer, map_name, planner, seed, n_evals) -> dict:
    job = {
        "exp": "e1_plan",
        "task": task,
        "donor": donor,
        "layer": int(layer),
        "map": map_name,
        "planner": planner,
        "seed": int(seed),
        "n_evals": int(n_evals),
    }
    job["key"] = job_key(job)
    return job


def run(
    job: dict,
    ckpt_base: str | Path,
    out: Path,
    encoder=None,
    run_plan=None,
    map_meta: dict | None = None,
) -> dict:
    """Plan and write metrics.json. ``run_plan`` defaults to ``pkw.wm.dinowm.run_plan``."""
    if run_plan is None:
        from pkw.wm.dinowm import run_plan
    config_name, overrides = plan_overrides(job, ckpt_base)
    res = run_plan(config_name, overrides, out / "plan", encoder=encoder)
    logs, cfg = res["logs"], res["cfg"]
    n = int(cfg["n_evals"])
    sr = float(logs["final_eval/success_rate"])
    try:
        import torch

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover
        gpu = "unknown"
    m = {
        **{k: job[k] for k in ("task", "donor", "layer", "map", "planner", "seed")},
        "success_rate": sr,
        "n_episodes": n,
        "n_successes": round(sr * n),
        "seconds_total": res["seconds"],
        "seconds_per_episode": res["seconds"] / n,
        "gpu": gpu,
        "key": job["key"],
        "config_name": config_name,
        "overrides": overrides,
        "map_geometry": (map_meta or {}).get("geometry"),
        "final_eval": {
            k: (float(v) if isinstance(v, (int, float)) else str(v)) for k, v in logs.items()
        },
    }
    write_metrics(out, m)
    return m


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--task", choices=sorted(TASKS), required=True)
    p.add_argument("--donor", required=True)
    p.add_argument("--layer", type=int, default=-1)
    p.add_argument("--map", required=True)
    p.add_argument("--planner", choices=["cem", "mpc_cem"], default="cem")
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--n-evals", type=int, default=5)
    p.add_argument("--ckpt-base", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--run-id", default=None)
    p.add_argument("--force", action="store_true", help="replace an existing test run")
    a = p.parse_args(argv)
    os.environ["DATASET_DIR"] = str(Path(a.data_dir).resolve())

    job = plan_job(a.task, a.donor, a.layer, a.map, a.planner, a.seed, a.n_evals)
    guard_test_once(job, force=a.force)
    encoder, meta = None, {"map": "identity"}
    if a.map == "own_wm":  # the checkpoint's own encoder is the donor (pkw.run.donor_wm)
        meta = {"map": "own_wm", "donor": a.donor}
    elif not (a.donor == "dinov2" and a.map == "identity"):
        from pkw.run.common import cached_encoder
        from pkw.run.maps import get_map
        from pkw.wm.adapter import SwappedEncoder

        m, meta = get_map(a.task, a.donor, a.layer, a.map)
        encoder = SwappedEncoder(cached_encoder(a.donor, a.device), m, layer=a.layer)
    out = make_run_dir({**job, "map_meta": meta}, run_id=a.run_id)
    res = run(job, a.ckpt_base, out, encoder=encoder, map_meta=meta)
    print(
        json.dumps(
            {
                k: res[k]
                for k in (
                    "task",
                    "donor",
                    "map",
                    "planner",
                    "seed",
                    "success_rate",
                    "n_episodes",
                    "seconds_per_episode",
                )
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
