"""Pool E0 runs into one success rate per task and planner, with a 95% bootstrap interval.

    uv run python -m pkw.wm.e0_summary [--root results/e0] [--out results/e0/summary.json]

Each run directory holds ``metrics.json`` (and DINO-WM's ``plan/plan_cfg.json``). Runs are keyed
by (task, planner, seed); when a key has several runs, the newest wins. Episodes from all seeds
of a (task, planner) are pooled, and the interval is over episodes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pkw.metrics.stats import bootstrap_ci
from pkw.wm.e0 import PAPER


def collect(root: Path) -> dict:
    runs: dict[tuple, tuple[float, dict]] = {}
    for m in root.glob("*/metrics.json"):
        d = json.loads(m.read_text())
        cfg_p = m.parent / "plan" / "plan_cfg.json"
        cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
        d["max_iter"] = (cfg.get("planner") or {}).get("max_iter")
        d["run_id"] = m.parent.name
        key = (d["task"], d["planner"], d["seed"])
        if key not in runs or m.stat().st_mtime > runs[key][0]:
            runs[key] = (m.stat().st_mtime, d)
    groups: dict[tuple, list[dict]] = {}
    for (task, planner, _), (_, d) in sorted(runs.items()):
        groups.setdefault((task, planner), []).append(d)
    out = {}
    for (task, planner), ds in groups.items():
        succ = []
        for d in ds:
            succ += [1.0] * d["n_successes"] + [0.0] * (d["n_episodes"] - d["n_successes"])
        ci = bootstrap_ci(succ)
        out[f"{task}/{planner}"] = {
            "success_rate": ci["mean"],
            "ci95": [ci["lo"], ci["hi"]],
            "n_episodes": ci["n"],
            "n_successes": int(sum(succ)),
            "paper": PAPER[task].get(planner),
            "seeds": [d["seed"] for d in ds],
            "max_iter": sorted({str(d["max_iter"]) for d in ds}),
            "gpu_seconds": sum(d["seconds_total"] for d in ds),
            "seconds_per_episode": sum(d["seconds_total"] for d in ds) / ci["n"],
            "gpus": sorted({d["gpu"] for d in ds}),
            "git_shas": sorted({d["git_sha"][:7] for d in ds}),
            "dino_wm_sha": sorted({d["dino_wm_sha"][:7] for d in ds}),
            "runs": [d["run_id"] for d in ds],
        }
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/e0")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    res = collect(Path(a.root))
    for k, v in res.items():
        lo, hi = v["ci95"]
        print(
            f"{k:22s} {v['n_successes']:3d}/{v['n_episodes']:<3d} = {v['success_rate']:.2f} "
            f"[{lo:.2f}, {hi:.2f}]  paper {v['paper']}  {v['seconds_per_episode']:.0f} s/ep  "
            f"max_iter {v['max_iter']}  {v['gpus']}"
        )
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
