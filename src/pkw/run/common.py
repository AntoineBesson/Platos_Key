"""Shared run plumbing: experiment configs, grid expansion, run directories, provenance.

Every run writes ``results/{exp}/{run_id}/`` with ``config.yaml`` (the resolved job config plus
git SHA and seed) and ``metrics.json`` (CLAUDE.md rule 5). A job's ``key`` is a hash of the
fields that define what is measured, so the launcher and the runners can tell whether a config
has already been run on test (rule 4: test once per config).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import subprocess
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "results"
CACHE = REPO / "cache"
CONFIGS = REPO / "configs" / "exp"

# Short donor names (pkw.encoders.ENCODERS) -> model_id used in cache/ paths.
MODEL_IDS = {
    "dinov2": "dinov2_vits14",
    "dinov3": "dinov3_vitb16",
    "siglip2": "siglip2_vitb16",
    # _r14: RoPE on the 14 x 14 input grid (audit BUG-01, 17 Dec 2026); the S5 caches under
    # vjepa2_vitl16 used the checkpoint's 16-token rows and must not be reused.
    "vjepa2": "vjepa2_vitl16_r14",
    "canvit": "canvit_vitb16",
}
RECIPIENT = "dinov2"
# Planning-val block (paper 4.2, fixed 15 Dec 2026): 4 seeds x 5 episodes, for planning-level
# choices (closed-loop E2 map); never used for a reported number. Evaluation stays 99 to 108.
PLANNING_VAL_SEEDS = (200, 201, 202, 203)

FULL_SCENE_FIRST = ("c2f", "eg_c2f")  # orders whose first glimpse is the whole scene
_CANVAS_DONOR = re.compile(r"^canvit_(c2f|eg_c2f|random)_t(\d+)(_pf)?$")
# Orders whose viewpoints are random draws (audit BUG-02): their canvases are now drawn per frame
# (``GlimpseCanvas(viewpoints="per_frame")``) and cached under a ``_pf`` name, so the S5 caches
# and maps (one shared draw per batch) are never reused for them. EG-C2F is deterministic.
RANDOM_VIEWPOINT_ORDERS = ("c2f", "random")


def canvas_donor(order: str, n_glimpses: int) -> str:
    """Name of the CanViT canvas after ``n_glimpses`` glimpses in ``order``, as a donor for
    caching and map fitting (E2 per-glimpse-count maps). One C2F or EG-C2F glimpse is the full
    scene, i.e. S1's CanViT donor; one random glimpse is not."""
    if int(n_glimpses) == 1 and order in FULL_SCENE_FIRST:
        return "canvit"
    suffix = "_pf" if order in RANDOM_VIEWPOINT_ORDERS else ""
    return f"canvit_{order}_t{int(n_glimpses)}{suffix}"


def canvas_viewpoints(name: str) -> str:
    """``per_frame`` for a ``_pf`` canvas donor (or EG-C2F, where it makes no difference),
    ``shared`` for an S5 random/C2F canvas name."""
    m = _CANVAS_DONOR.match(name)
    if m and m.group(1) in RANDOM_VIEWPOINT_ORDERS and not m.group(3):
        return "shared"
    return "per_frame"


def parse_canvas_donor(name: str) -> tuple[str, int] | None:
    """(order, n_glimpses) for a ``canvas_donor`` name, else None."""
    m = _CANVAS_DONOR.match(name)
    return (m.group(1), int(m.group(2))) if m else None


# DINO-WM task name -> (checkpoint folder under outputs/, dataset folder under DATASET_DIR,
#                       plan config of the closed-loop setting).
TASKS = {
    "pusht": ("pusht", "pusht_noise", "plan_pusht"),
    "wall": ("wall_single", "wall_single", "plan_wall"),
    "point_maze": ("point_maze", "point_maze", "plan_point_maze"),
}


def git_sha(path: Path = REPO) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=path, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def load_exp_config(path_or_name: str | Path) -> dict:
    """Read ``configs/exp/{name}.yaml`` (or a path)."""
    p = Path(path_or_name)
    if not p.suffix:
        p = CONFIGS / f"{p}.yaml"
    cfg = yaml.safe_load(p.read_text())
    cfg.setdefault("exp", p.stem)
    return cfg


def expand_jobs(cfg: dict, phases: list[str] | None = None) -> list[dict]:
    """One dict per job: ``defaults`` updated with one point of each phase's ``grid``.

    A phase is ``{name, grid: {field: [values]}, overrides: {...}, only: {field: [values]}}``.
    ``overrides`` apply to every job of the phase; ``per`` maps a field value to more overrides
    (for example fewer episodes for the floor maps). Duplicate jobs across phases are dropped.
    """
    jobs, seen = [], set()
    for ph in cfg["phases"]:
        if phases and ph["name"] not in phases:
            continue
        grid = ph["grid"]
        fields = list(grid)
        for values in itertools.product(*(grid[f] for f in fields)):
            job = {
                **cfg.get("defaults", {}),
                **ph.get("overrides", {}),
                **dict(zip(fields, values, strict=True)),
            }
            for field, table in (ph.get("per") or cfg.get("per") or {}).items():
                job.update(table.get(job.get(field), {}))
            job["exp"] = cfg["exp"]
            job["phase"] = ph["name"]
            k = job_key(job)
            if k in seen:
                continue
            seen.add(k)
            job["key"] = k
            jobs.append(job)
    return jobs


# Fields that do not change what is measured, so they stay out of the key.
_NON_KEY = {"phase", "key", "exp_note", "partition", "time_limit"}


def job_key(job: dict) -> str:
    core = {k: v for k, v in sorted(job.items()) if k not in _NON_KEY}
    return hashlib.sha1(json.dumps(core, sort_keys=True, default=str).encode()).hexdigest()[:10]


def job_name(job: dict) -> str:
    """Readable run id stem, e.g. ``pusht_dinov3_L-1_procrustes_s99``."""
    parts = [
        job.get("task"),
        job.get("donor"),
        f"L{job.get('layer')}" if "layer" in job else None,
        job.get("map"),
        job.get("order"),
        f"t{job['n_glimpses']}" if "n_glimpses" in job else None,
        f"s{job['seed']}" if "seed" in job else None,
    ]
    return "_".join(str(p) for p in parts if p is not None)


def make_run_dir(job: dict, root: Path = RESULTS, run_id: str | None = None) -> Path:
    """Create ``results/{exp}/{run_id}/`` and write ``config.yaml`` with SHA and seed."""
    run_id = run_id or f"{job_name(job)}_{time.strftime('%Y%m%d-%H%M%S')}"
    out = Path(root) / job["exp"] / run_id
    out.mkdir(parents=True, exist_ok=True)
    cfg = {
        **job,
        "git_sha": git_sha(),
        "dino_wm_sha": git_sha(REPO / "third_party" / "dino_wm"),
        "seed": job.get("seed", 0),
        "run_id": run_id,
    }
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True))
    return out


def write_metrics(out: Path, metrics: dict) -> Path:
    Path(out).mkdir(parents=True, exist_ok=True)
    p = Path(out) / "metrics.json"
    p.write_text(json.dumps(metrics, indent=2, default=_jsonable))
    return p


def _jsonable(x):
    try:
        import torch

        if isinstance(x, torch.Tensor):
            return x.tolist()
    except ImportError:  # pragma: no cover
        pass
    return str(x)


def completed(exp: str, root: Path = RESULTS) -> dict[str, Path]:
    """{job key: run dir} for every finished run (has metrics.json) of an experiment."""
    done = {}
    for m in sorted((Path(root) / exp).glob("*/metrics.json"), key=lambda p: p.stat().st_mtime):
        cfg_p = m.parent / "config.yaml"
        if cfg_p.exists():
            k = (yaml.safe_load(cfg_p.read_text()) or {}).get("key")
            if k:
                done[k] = m.parent
    return done


def guard_test_once(job: dict, root: Path = RESULTS, force: bool = False) -> None:
    """Refuse to rerun a test config that already has results (rule 4), unless forced."""
    done = completed(job["exp"], root)
    if job.get("key") in done and not force:
        raise RuntimeError(
            f"{job['exp']} config {job['key']} already ran on test ({done[job['key']]}); "
            "rule 4 allows one test run per config. Pass --force only to replace a broken run."
        )


_ENCODERS: dict = {}


def cached_encoder(donor: str, device):
    """build_donor(donor) (S1 encoders and the control donors), kept across the jobs of one
    array task (one donor at a time)."""
    k = (donor, str(device))
    if k not in _ENCODERS:
        from pkw.run.controls import build_donor

        _ENCODERS.clear()
        _ENCODERS[k] = build_donor(donor, device=device)
    return _ENCODERS[k]
