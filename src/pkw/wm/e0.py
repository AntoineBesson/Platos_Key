"""E0: reproduce DINO-WM planning with the released checkpoints.

    uv run python -m pkw.wm.e0 --task pusht --ckpt-base $CKPT --data-dir $DATASET_DIR [--seed 99]

Runs DINO-WM's own planning (``pkw.wm.dinowm.run_plan``) with the repo's plan config for the task
(``plan_pusht.yaml``, ``plan_wall.yaml``, ``plan_point_maze.yaml``) and writes
``results/e0/{run_id}/`` with ``config.yaml``, ``metrics.json`` (success rate, episode count,
seconds per episode, git SHA, seed) and DINO-WM's own outputs in ``plan/``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import yaml

from pkw.wm.dinowm import REPO, run_plan

# goal_source of each task's own plan config, reused for the open-loop CEM runs (plan.yaml).
GOAL_SOURCE = {"pusht": "dset", "wall": "random_state", "point_maze": "random_state"}

TASKS = {
    "pusht": ("plan_pusht", "pusht"),
    "wall": ("plan_wall", "wall_single"),
    "point_maze": ("plan_point_maze", "point_maze"),
}

# DINO-WM paper (arXiv 2411.04983 v2), Table 8: success rate over 50 episodes.
PAPER = {
    "pusht": {"mpc_cem": 0.90, "cem": 0.86, "gd": 0.28},
    "wall": {"mpc_cem": 0.96, "cem": 0.74},
    "point_maze": {"mpc_cem": 0.98, "cem": 0.80, "gd": 0.22},
}


def git_sha(path: Path = REPO) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
    except Exception:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--task", choices=sorted(TASKS), required=True)
    p.add_argument("--ckpt-base", required=True, help="folder holding outputs/<model_name>/")
    p.add_argument("--data-dir", required=True, help="DATASET_DIR, holding pusht_noise/ etc.")
    p.add_argument("--seed", type=int, default=99)
    p.add_argument(
        "--planner",
        choices=["mpc_cem", "cem"],
        default="mpc_cem",
        help="mpc_cem: the task's plan config (paper Table 1); cem: open loop, "
        "conf/planner/cem.yaml (paper Table 8)",
    )
    p.add_argument("--n-evals", type=int, default=None, help="default: the config's (50)")
    p.add_argument("--out-root", default=str(REPO / "results" / "e0"))
    p.add_argument("--run-id", default=None)
    p.add_argument("overrides", nargs="*", help="extra Hydra overrides, e.g. planner=cem")
    a = p.parse_args(argv)

    os.environ["DATASET_DIR"] = str(Path(a.data_dir).resolve())
    config_name, model_name = TASKS[a.task]
    extra = []
    if a.planner == "cem":
        config_name = "plan"
        extra = ["planner=cem", f"goal_source={GOAL_SOURCE[a.task]}", "n_evals=50"]
    overrides = [
        *extra,
        f"model_name={model_name}",
        f"ckpt_base_path={Path(a.ckpt_base).resolve()}",
        f"seed={a.seed}",
        *([f"n_evals={a.n_evals}"] if a.n_evals else []),
        *a.overrides,
    ]
    run_id = a.run_id or f"{a.task}_{a.planner}_s{a.seed}_{time.strftime('%Y%m%d-%H%M%S')}"
    out = Path(a.out_root) / run_id
    out.mkdir(parents=True, exist_ok=True)
    sha, sub_sha = git_sha(), git_sha(REPO / "third_party" / "dino_wm")
    (out / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "task": a.task,
                "config_name": config_name,
                "overrides": overrides,
                "seed": a.seed,
                "git_sha": sha,
                "dino_wm_sha": sub_sha,
            }
        )
    )

    res = run_plan(config_name, overrides, out / "plan")
    cfg, logs = res["cfg"], res["logs"]
    n = int(cfg["n_evals"])
    import torch

    planner = cfg["planner"]["name"]
    sr = float(logs["final_eval/success_rate"])
    metrics = {
        "task": a.task,
        "planner": planner,
        "success_rate": sr,
        "n_episodes": n,
        "n_successes": round(sr * n),
        "paper_success_rate": PAPER[a.task].get(planner),
        "goal_source": cfg["goal_source"],
        "goal_H": cfg["goal_H"],
        "seconds_total": res["seconds"],
        "seconds_per_episode": res["seconds"] / n,
        "note_timing": "seconds_total / n; CEM plans episodes one after another, MPC adds"
        " replanning rounds until every episode succeeds",
        "dedup_encoder": True,
        "attn_chunk": int(os.environ.get("PKW_ATTN_CHUNK", "64")),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seed": a.seed,
        "git_sha": sha,
        "dino_wm_sha": sub_sha,
        "final_eval": {
            k: (float(v) if isinstance(v, (int, float)) else str(v)) for k, v in logs.items()
        },
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
