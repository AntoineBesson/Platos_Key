"""Sweep launcher: expand an experiment config, print the jobs and the GPU-hour estimate,
write a Slurm array for the school cluster, and submit only after an explicit yes.

    uv run python -m pkw.run.sweep e1_plan --phase week3            # print plan and estimate
    uv run python -m pkw.run.sweep e1_plan --phase week3 --write    # + write the array files
    uv run python -m pkw.run.sweep e1_plan --phase week3 --submit   # + ask, then sbatch

Jobs already finished on test (same key, ``results/{exp}/*/config.yaml``) are skipped (rule 4).
Each experiment also needs its prerequisites (caches and map fits, ``pkw.run.prep``); one prep
task per env runs first and the array depends on it.

Cost model (``SECONDS``): measured E0 times per episode on the cluster (docs/EXPERIMENTS.md,
50 episodes each). Open-loop CEM costs the same whatever the encoder, since every episode runs
its 30 CEM steps. MPC runs until success or 5 rounds, so a failing swap costs up to 5 CEM plans
per episode: the estimate gives a low (native-like) and a high (every episode fails) number.
Donor overhead per episode is small (CEM encodes the repeated start frame once per step), and
each job pays a fixed start-up cost for loading the checkpoint, donor weights and map.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from pkw.run.common import RESULTS, completed, expand_jobs, job_name, load_exp_config

# Seconds per planning episode, from E0 (docs/EXPERIMENTS.md). (task, planner) -> (seconds, gpu).
SECONDS = {
    ("pusht", "cem"): (196, "P100"),
    ("wall", "cem"): (76, "P100"),
    ("point_maze", "cem"): (117, "P100"),
    ("pusht", "mpc_cem"): (357, "RTX 3090"),
    ("wall", "mpc_cem"): (66, "P100"),
    ("point_maze", "mpc_cem"): (102, "P100"),
}
MPC_MAX_ROUNDS = 5
# Per-episode slowdown of a swapped encoder vs native. dinov3 measured in the E1 smoke
# (1 Dec 2026, P100, PushT CEM: 276 s vs 196 s native); siglip2 and canvit (ViT-B) assumed equal;
# vjepa2 (ViT-L, 2-frame clip) scaled up as a guess until measured.
DONOR_FACTOR = {
    "dinov2": 1.0,
    "dinov3": 1.41,
    "siglip2": 1.41,
    "vjepa2": 1.8,
    "canvit": 1.45,
    "dinov2_b": 1.3,  # ViT-B at 196 px, guess between dinov2 and dinov3
    "dinov2_lr128": 1.0,
}
STARTUP_S = 180  # per array task: env sync, donor weights, first CUDA kernels
PER_PLAN_JOB_S = 45  # per planning job: DINO-WM reloads its checkpoint and builds the envs
ROLLOUT_S_PER_MAP = 420  # e1_rollout: 200 windows, 16 candidates, H = 10; smoke: 2 maps in 20.5 min
# including start-up (dinov3, P100), so ~7 min per map after DONOR_FACTOR
CACHE_S_PER_FRAME = 0.03  # 5,000 frames in about 2.5 min per encoder on a P100 (S3 cache run)
FIT_S = {"learned_linear": 120, "mlp": 240, "wm_linear": 5400}  # GPU s
# wm_linear: caching 2,400 windows x 3 frames for donor and DINOv2, then 2 x 20 epochs through the
# predictor: 85 min for dinov3 on PushT on a P100 (job 1158565, 15 Dec 2026)


def plan_episode_seconds(job: dict) -> tuple[float, float]:
    """(low, high) seconds for one planning episode of this job."""
    base, _ = SECONDS[(job["task"], job["planner"])]
    f = DONOR_FACTOR.get(job.get("donor", "dinov2"), 1.05)
    if job.get("n_glimpses"):
        f += 0.005 * job["n_glimpses"]  # one CanViT glimpse step per extra glimpse per encode
    if job["planner"] == "cem":
        return base * f, base * f
    cem, _ = SECONDS[(job["task"], "cem")]
    return base * f, MPC_MAX_ROUNDS * cem * f


def job_seconds(job: dict) -> tuple[float, float]:
    if job["exp"] == "e1_rollout":
        s = ROLLOUT_S_PER_MAP * DONOR_FACTOR.get(job["donor"], 1.45) / 1.41
        return s, s
    lo, hi = plan_episode_seconds(job)
    n = int(job["n_evals"])
    return n * lo + PER_PLAN_JOB_S, n * hi + PER_PLAN_JOB_S


def group_jobs(jobs: list[dict], group_by: list[str] | None) -> list[list[dict]]:
    """Jobs that share ``group_by`` fields run in one array task (shared start-up)."""
    if not group_by:
        return [[j] for j in jobs]
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for j in jobs:
        groups[tuple(j.get(k) for k in group_by)].append(j)
    return list(groups.values())


def task_seconds(group: list[dict]) -> tuple[float, float]:
    lo = sum(job_seconds(j)[0] for j in group) + STARTUP_S
    hi = sum(job_seconds(j)[1] for j in group) + STARTUP_S
    return lo, hi


def _cache_factor(enc: str) -> float:
    """Encoding cost relative to DINOv2; a CanViT canvas after n glimpses runs n glimpses."""
    from pkw.run.common import parse_canvas_donor
    from pkw.run.e2_closed import MAX_ROUNDS, parse_acc_donor

    parsed = parse_canvas_donor(enc)
    if parsed:
        return DONOR_FACTOR["canvit"] * parsed[1]
    acc = parse_acc_donor(enc)
    if acc:  # on average (R + 1) / 2 rounds of g glimpses, plus decoding R frames
        return DONOR_FACTOR["canvit"] * acc[1] * (MAX_ROUNDS + 1) / 2 + 1.0
    return DONOR_FACTOR.get(enc, 1.05)


def prep_seconds(prep: dict) -> float:
    """Caching missing splits plus fitting maps, for one env."""
    s = STARTUP_S
    for split, encs in prep["missing"].items():
        frames = 5000 if split == "fit" else 1000
        f = {e: _cache_factor(e) for e in encs}
        s += sum(frames * CACHE_S_PER_FRAME * f[e] for e in encs)  # one pass caches all layers
    s += sum(FIT_S.get(m, 10) for _, _, m in prep["triples"])
    return s


def preps_for(jobs: list[dict], cache_root: Path | None = None) -> list[dict]:
    from pkw.run.prep import missing_caches

    by_task: dict[str, dict] = {}
    for j in jobs:
        p = by_task.setdefault(
            j["task"],
            {"task": j["task"], "donors": set(), "layers": set(), "maps": set(), "triples": set()},
        )
        if j.get("map") not in ("identity", "own_wm"):
            donor = j["donor"]
            if j.get("exp") == "e2_glimpse":
                from pkw.run.e2_glimpse import map_donor

                donor = map_donor(j)
            p["donors"].add(donor)
            p["layers"].add(int(j.get("layer", -1)))
            p["maps"].add(j["map"])
            p["triples"].add((donor, int(j.get("layer", -1)), j["map"]))
    from pkw.run.controls import with_references

    out = []
    for t, p in sorted(by_task.items()):
        if not p["donors"]:
            continue
        p["triples"] = set(with_references(sorted(p["triples"])))
        p["donors"] |= {d for d, _, _ in p["triples"]}
        p = {k: sorted(v) if isinstance(v, set) else v for k, v in p.items()}
        kw = {"root": cache_root} if cache_root else {}
        from pkw.run.controls import cache_pairs

        pairs = cache_pairs(t, p["triples"])
        p["missing"] = (
            missing_caches(t, p["donors"], p["layers"], pairs=pairs, **kw) if pairs else {}
        )
        out.append(p)
    return out


def job_argv(job: dict) -> list[str]:
    """Command-line arguments of one job (after ``python -m``)."""
    if job["exp"] == "e1_plan":
        return [
            "pkw.run.e1_plan",
            "--task",
            job["task"],
            "--donor",
            job["donor"],
            "--layer",
            str(job["layer"]),
            "--map",
            job["map"],
            "--planner",
            job["planner"],
            "--seed",
            str(job["seed"]),
            "--n-evals",
            str(job["n_evals"]),
        ]
    if job["exp"] == "e1_rollout":
        return [
            "pkw.run.e1_rollout",
            "--task",
            job["task"],
            "--donor",
            job["donor"],
            "--layer",
            str(job["layer"]),
            "--map",
            job["map"],
            "--n-windows",
            str(job["n_windows"]),
            "--horizon",
            str(job["horizon"]),
            "--n-candidates",
            str(job["n_candidates"]),
            "--seed",
            str(job["seed"]),
            *(["--metrics", job["metrics"]] if job.get("metrics") else []),
        ]
    if job["exp"] == "e2_glimpse":
        return [
            "pkw.run.e2_glimpse",
            "--task",
            job["task"],
            "--order",
            job["order"],
            "--n-glimpses",
            str(job["n_glimpses"]),
            "--map",
            job["map"],
            "--planner",
            job["planner"],
            "--seed",
            str(job["seed"]),
            "--n-evals",
            str(job["n_evals"]),
            "--glimpse-seed",
            str(job.get("glimpse_seed", 0)),
            "--map-fit",
            job.get("map_fit", "t1"),
            "--mode",
            job.get("mode", "fresh"),
        ]
    raise KeyError(job["exp"])


def prep_argv(p: dict) -> list[str]:
    return [
        "pkw.run.prep",
        "--task",
        p["task"],
        "--donors",
        *p["donors"],
        "--layers",
        *map(str, p["layers"]),
        "--maps",
        *p["maps"],
        "--pairs",
        *(f"{d}:{L}:{m}" for d, L, m in p["triples"]),
    ]


def _canonical(jobs: list[dict]) -> list[dict]:
    """E2 jobs keyed exactly as pkw.run.e2_glimpse keys them (a per-t map that is the t1
    CanViT map gives the t1 job), duplicates dropped."""
    from pkw.run.common import canvas_donor, job_key

    out, seen = [], set()
    for j in jobs:
        if j.get("exp") == "e2_glimpse":
            from pkw.run.e2_glimpse import glimpse_job

            # Validates the job (e.g. an unset closed-loop map) before anything is submitted.
            g = glimpse_job(
                j["task"],
                j["order"],
                j["n_glimpses"],
                j["map"],
                j["planner"],
                j["seed"],
                j["n_evals"],
                j.get("glimpse_seed", 0),
                mode=j.get("mode", "fresh"),
                map_fit=j.get("map_fit", "t1"),
            )
            if "viewpoints" in g and j.get("viewpoints") != g["viewpoints"]:
                j = {**j, "viewpoints": g["viewpoints"]}  # per-frame draws (audit BUG-02)
                j["key"] = job_key(j)
        if (
            j.get("exp") == "e2_glimpse"
            and j.get("map_fit") == "per_t"
            and canvas_donor(j["order"], j["n_glimpses"]) == "canvit"
        ):
            j = {k: v for k, v in j.items() if k not in ("map_fit", "key")}
            j["key"] = job_key(j)
        if j["key"] not in seen:
            seen.add(j["key"])
            out.append(j)
    return out


def build(
    exp: str,
    phases: list[str] | None = None,
    results: Path = RESULTS,
    cache_root: Path | None = None,
) -> dict:
    cfg = load_exp_config(exp)
    jobs = _canonical(expand_jobs(cfg, phases))
    done = completed(cfg["exp"], results)
    todo = [j for j in jobs if j["key"] not in done]
    # A phase may group more finely than the experiment (long MPC jobs: one seed per task).
    by_phase: dict[str, list[dict]] = defaultdict(list)
    for j in todo:
        by_phase[j.get("phase")].append(j)
    gb = {ph["name"]: ph.get("group_by", cfg.get("group_by")) for ph in cfg["phases"]}
    groups = [g for ph, js in by_phase.items() for g in group_jobs(js, gb.get(ph))]
    tasks = [{"jobs": g, "seconds": task_seconds(g)} for g in groups]
    preps = preps_for(todo, cache_root)
    for p in preps:
        p["seconds"] = prep_seconds(p)
    return {
        "exp": cfg["exp"],
        "phases": phases or [ph["name"] for ph in cfg["phases"]],
        "n_jobs": len(jobs),
        "n_done": len(jobs) - len(todo),
        "tasks": tasks,
        "preps": preps,
        "partition": cfg.get("partition", "P100"),
    }


def estimate(plan: dict, max_parallel: int = 4) -> dict:
    lo = sum(t["seconds"][0] for t in plan["tasks"]) / 3600
    hi = sum(t["seconds"][1] for t in plan["tasks"]) / 3600
    prep = sum(p["seconds"] for p in plan["preps"]) / 3600
    longest = max((t["seconds"][1] for t in plan["tasks"]), default=0) / 3600
    wall = max(hi / max(1, max_parallel), longest) + prep / max(
        1, min(max_parallel, len(plan["preps"]) or 1)
    )
    episodes = sum(int(j.get("n_evals", 0)) for t in plan["tasks"] for j in t["jobs"])
    return {
        "gpu_hours_low": lo + prep,
        "gpu_hours_high": hi + prep,
        "prep_gpu_hours": prep,
        "episodes": episodes,
        "array_tasks": len(plan["tasks"]),
        "longest_task_hours": longest,
        "wall_hours_at_parallel": wall,
        "max_parallel": max_parallel,
    }


def describe(plan: dict, est: dict) -> str:
    lines = [
        f"{plan['exp']} phases {', '.join(plan['phases'])}: {plan['n_jobs']} jobs, "
        f"{plan['n_done']} already done, {est['array_tasks']} array tasks to run"
    ]
    for p in plan["preps"]:
        miss = (
            "; ".join(
                f"{s}: " + ", ".join(f"{e} L{','.join(map(str, Ls))}" for e, Ls in enc.items())
                for s, enc in p["missing"].items()
            )
            or "none"
        )
        lines.append(
            f"  prep {p['task']}: caches missing [{miss}]; fit {len(p['maps'])} maps x "
            f"{len(p['donors'])} donors; ~{p['seconds'] / 3600:.2f} GPU h"
        )
    rows = defaultdict(lambda: [0, 0, 0.0, 0.0])
    for t in plan["tasks"]:
        for j in t["jobs"]:
            k = (
                j["task"],
                j.get("donor"),
                j.get("map"),
                j.get("order"),
                j.get("n_glimpses"),
                j.get("planner"),
            )
            r = rows[k]
            r[0] += 1
            r[1] += int(j.get("n_evals", 0))
            s = job_seconds(j)
            r[2] += s[0]
            r[3] += s[1]
    lines.append(f"  {'task':10s} {'donor':8s} {'map':20s} {'extra':12s} jobs  eps  GPU h")
    for k, (n, eps, lo, hi) in sorted(rows.items(), key=lambda kv: str(kv[0])):
        extra = "" if k[3] is None else f"{k[3]} t{k[4]}"
        h = f"{lo / 3600:.1f}" if abs(hi - lo) < 1 else f"{lo / 3600:.1f}-{hi / 3600:.1f}"
        lines.append(
            f"  {k[0]:10s} {str(k[1]):8s} {str(k[2]):20s} {extra:12s} {n:4d} {eps:4d}  {h}"
        )
    span = (
        f"{est['gpu_hours_low']:.1f}"
        if abs(est["gpu_hours_high"] - est["gpu_hours_low"]) < 0.05
        else f"{est['gpu_hours_low']:.1f} to {est['gpu_hours_high']:.1f}"
    )
    lines.append(
        f"TOTAL ~{span} GPU hours ({plan['partition']}-equivalent, incl. "
        f"{est['prep_gpu_hours']:.1f} h prep), {est['episodes']} planning episodes; "
        f"about {est['wall_hours_at_parallel']:.1f} h of wall time at "
        f"{est['max_parallel']} jobs in parallel; longest task "
        f"{est['longest_task_hours']:.1f} h"
    )
    return "\n".join(lines)


def write_array(plan: dict, est: dict, out_root: Path = RESULTS / "sweeps") -> Path:
    """jobs.jsonl (one array task per line), preps.jsonl, plan.txt. Returns the folder."""
    out = (
        Path(out_root)
        / f"{plan['exp']}_{'+'.join(plan['phases'])}_{time.strftime('%Y%m%d-%H%M%S')}"
    )
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "jobs.jsonl", "w") as f:
        for t in plan["tasks"]:
            f.write(
                json.dumps(
                    {
                        "argvs": [job_argv(j) for j in t["jobs"]],
                        "names": [job_name(j) for j in t["jobs"]],
                        "seconds_high": t["seconds"][1],
                    }
                )
                + "\n"
            )
    with open(out / "preps.jsonl", "w") as f:
        for p in plan["preps"]:
            f.write(
                json.dumps(
                    {
                        "argvs": [prep_argv(p)],
                        "names": [f"prep_{p['task']}"],
                        "seconds_high": p["seconds"],
                    }
                )
                + "\n"
            )
    (out / "plan.txt").write_text(describe(plan, est) + "\n")
    return out


def time_limit(seconds: float) -> str:
    s = int(math.ceil((seconds * 1.5 + 600) / 60) * 60)  # 50% margin plus 10 min
    return f"{s // 3600}:{(s % 3600) // 60:02d}:00"


def sbatch_commands(
    folder: Path, plan: dict, est: dict, max_parallel: int, partition: str
) -> list[list[str]]:
    """Prep array first, then the job array with afterok on it (``PREP_JOBID`` placeholder)."""
    script = "scripts/cluster/sweep.sh"
    cmds = []
    n_prep = len(plan["preps"])
    common = ["--partition", partition, "--output", "$HOME/pkw_jobs/%x_%A_%a.out"]
    if n_prep:
        t = max(p["seconds"] for p in plan["preps"])
        cmds.append(
            [
                "sbatch",
                "--parsable",
                f"--job-name={plan['exp']}_prep",
                *common,
                f"--array=0-{n_prep - 1}%{max_parallel}",
                f"--time={time_limit(t)}",
                f"--export=ALL,JOBS={folder}/preps.jsonl",
                script,
            ]
        )
    t = max((x["seconds"][1] for x in plan["tasks"]), default=0)
    dep = ["--dependency=afterok:PREP_JOBID"] if n_prep else []
    cmds.append(
        [
            "sbatch",
            "--parsable",
            f"--job-name={plan['exp']}",
            *common,
            *dep,
            f"--array=0-{len(plan['tasks']) - 1}%{max_parallel}",
            f"--time={time_limit(t)}",
            f"--export=ALL,JOBS={folder}/jobs.jsonl",
            script,
        ]
    )
    return cmds


def run_line(jobs_file: str, index: int, ckpt_base: str, data_dir: str) -> int:
    """Run array task ``index`` of a jobs file (called by scripts/cluster/sweep.sh)."""
    import importlib

    line = Path(jobs_file).read_text().splitlines()[index]
    task = json.loads(line)
    failures = 0
    for argv, name in zip(task["argvs"], task["names"], strict=True):
        mod, args = argv[0], argv[1:] + ["--ckpt-base", ckpt_base, "--data-dir", data_dir]
        print(f"== {name}: python -m {mod} {shlex.join(args)}", flush=True)
        try:
            rc = importlib.import_module(mod).main(args)
        except RuntimeError as e:  # already run on test: skip, keep going
            if "rule 4" in str(e):
                print(f"skip {name}: {e}", flush=True)
                continue
            raise
        except Exception as e:  # one failing config should not kill the rest of the group
            print(f"FAILED {name}: {type(e).__name__}: {e}", flush=True)
            failures += 1
            continue
        failures += int(rc != 0)
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("exp", nargs="?", help="e1_rollout | e1_plan | e2_glimpse (configs/exp)")
    p.add_argument("--phase", nargs="+", default=None)
    p.add_argument("--max-parallel", type=int, default=4, help="Slurm array throttle (%%N)")
    p.add_argument("--partition", default=None)
    p.add_argument("--write", action="store_true", help="write the array files")
    p.add_argument("--submit", action="store_true", help="write, ask, then sbatch")
    p.add_argument("--yes", action="store_true", help="answer yes (only after a human approved)")
    p.add_argument("--json", action="store_true", help="print the estimate as JSON")
    p.add_argument("--run-line", nargs=2, metavar=("JOBS", "INDEX"), help=argparse.SUPPRESS)
    p.add_argument("--ckpt-base", default=None)
    p.add_argument("--data-dir", default=None)
    a = p.parse_args(argv)
    if a.run_line:
        return run_line(a.run_line[0], int(a.run_line[1]), a.ckpt_base, a.data_dir)
    if not a.exp:
        p.error("exp is required")

    plan = build(a.exp, a.phase)
    est = estimate(plan, a.max_parallel)
    partition = a.partition or plan["partition"]
    print(describe(plan, est))
    if a.json:
        print(json.dumps(est, indent=2))
    if not plan["tasks"]:
        print("nothing to run")
        return 0
    if not (a.write or a.submit):
        return 0
    folder = write_array(plan, est)
    cmds = sbatch_commands(folder, plan, est, a.max_parallel, partition)
    print(f"wrote {folder}")
    for c in cmds:
        print("  " + shlex.join(c))
    if not a.submit:
        return 0
    if not a.yes:
        if not sys.stdin.isatty():
            print("not submitting: no terminal to confirm on; rerun with --yes once approved")
            return 1
        ans = input(
            f"Submit {est['array_tasks']} array tasks, about {est['gpu_hours_high']:.1f} "
            f"GPU hours, to {partition}? [y/N] "
        )
        if ans.strip().lower() not in ("y", "yes"):
            print("not submitted")
            return 1
    prep_id = None
    for c in cmds:
        if prep_id:
            c = [x.replace("PREP_JOBID", prep_id) for x in c]
        r = subprocess.run(
            [x.replace("$HOME", str(Path.home())) for x in c],
            check=True,
            capture_output=True,
            text=True,
        )
        jid = r.stdout.strip().split(";")[0]
        print(f"submitted {c[2]}: {jid}")
        if "prep" in c[2]:
            prep_id = jid
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
