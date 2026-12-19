"""One command per experiment: pool its runs into tables (CSV) and quick-look plots.

    uv run python -m pkw.run.summary e1_plan      # results/e1_plan/summary.csv (+ .json, .png)
    uv run python -m pkw.run.summary e1_rollout   # results/e1_rollout/summary.csv (per horizon)
    uv run python -m pkw.run.summary e2_glimpse   # results/e2_glimpse/summary.csv

Planning runs are pooled over seeds per config; intervals are 95% percentile bootstraps over
episodes. Retention divides by the native success of the same task and planner from E0
(``results/e0``). When the E1 config ran the same seeds as E0 (it does by default, so start and
goal states match), the retention interval resamples seeds jointly for both (paired); otherwise
the two are resampled independently. ``e1_plan`` also writes the RQ2 table: Spearman correlation,
across (donor, layer, map) configs of a task, between each val geometry score and retention.
Figures for posts are S6's (reports/); the PNGs here are quick looks only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
import yaml

from pkw.metrics import bootstrap_ci, spearman
from pkw.metrics.stats import ratio_of_means_ci
from pkw.run.common import RESULTS

N_BOOT = 10_000


def _runs(root: Path) -> list[dict]:
    """metrics.json of every run; the newest run wins per job key."""
    by_key: dict = {}
    for m in root.glob("*/metrics.json"):
        d = json.loads(m.read_text())
        cfg_p = m.parent / "config.yaml"
        if cfg_p.exists():  # job fields metrics.json may lack (map_fit before 7 Dec)
            cfg = yaml.safe_load(cfg_p.read_text()) or {}
            # git_sha: audit BUG-12; viewpoints: E2 per-frame reruns (BUG-02) are in config only
            for f in ("map_fit", "key", "git_sha", "viewpoints"):
                if f in cfg and f not in d:
                    d[f] = cfg[f]
        d["run_id"] = m.parent.name
        k = d.get("key") or m.parent.name
        if k not in by_key or m.stat().st_mtime > by_key[k][0]:
            by_key[k] = (m.stat().st_mtime, d)
    return [d for _, d in by_key.values()]


def native_by_seed(e0_root: Path) -> dict[tuple[str, str], dict[int, tuple[int, int]]]:
    """{(task, planner): {seed: (successes, episodes)}} from E0 runs.

    Per seed, the run with the most episodes wins, then the newest (audit BUG-11: a short debug
    run on a seed used to replace the 5-episode baseline)."""
    out: dict = defaultdict(dict)
    best: dict = {}
    for m in Path(e0_root).glob("*/metrics.json"):
        d = json.loads(m.read_text())
        k = (d["task"], d["planner"], d["seed"])
        rank = (int(d["n_episodes"]), m.stat().st_mtime)
        if k not in best or rank > best[k]:
            best[k] = rank
            out[(d["task"], d["planner"])][int(d["seed"])] = (
                int(d["n_successes"]),
                int(d["n_episodes"]),
            )
    return dict(out)


def _episodes(per_seed: dict[int, tuple[int, int]]) -> list[float]:
    v: list[float] = []
    for s, n in per_seed.values():
        v += [1.0] * s + [0.0] * (n - s)
    return v


def retention_ci(
    swap: dict[int, tuple[int, int]],
    nat: dict[int, tuple[int, int]],
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> dict:
    """Retention = pooled swapped success / pooled native success, with a bootstrap interval.

    Paired (resample shared seeds jointly) when every swapped seed has a native run, else the
    episodes of each side are resampled independently. When paired, the point estimate uses the
    native runs of the shared seeds only, the same estimand as the interval (audit BUG-07; it
    used to divide by every native seed while the interval resampled the shared ones)."""
    g = torch.Generator().manual_seed(seed)
    shared = sorted(set(swap) & set(nat))
    nat_used = {k: nat[k] for k in shared} if shared and set(swap) <= set(nat) else nat
    s_tot = sum(s for s, _ in swap.values()) / max(1, sum(n for _, n in swap.values()))
    n_tot = sum(s for s, _ in nat_used.values()) / max(1, sum(n for _, n in nat_used.values()))
    point = s_tot / n_tot if n_tot > 0 else math.nan
    if shared and set(swap) <= set(nat):
        S = torch.tensor(
            [[swap[k][0], swap[k][1], nat[k][0], nat[k][1]] for k in shared], dtype=torch.float64
        )
        idx = torch.randint(len(shared), (n_boot, len(shared)), generator=g)
        b = S[idx].sum(1)
        ratio = (b[:, 0] / b[:, 1]) / (b[:, 2] / b[:, 3])
        paired = True
    else:
        a = torch.tensor(_episodes(swap), dtype=torch.float64)
        c = torch.tensor(_episodes(nat), dtype=torch.float64)
        ra = a[torch.randint(len(a), (n_boot, len(a)), generator=g)].mean(1)
        rc = c[torch.randint(len(c), (n_boot, len(c)), generator=g)].mean(1)
        ratio = ra / rc
        paired = False
    ratio = ratio[torch.isfinite(ratio)]
    lo, hi = (
        torch.quantile(ratio, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
        if ratio.numel()
        else (math.nan, math.nan)
    )
    return {"retention": point, "lo": lo, "hi": hi, "paired": paired}


def summarize_plan(
    exp: str,
    results: Path = RESULTS,
    e0_root: Path | None = None,
    group_fields=("task", "donor", "layer", "map", "planner"),
) -> list[dict]:
    root = Path(results) / exp
    natives = native_by_seed(e0_root or Path(results) / "e0")
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for d in _runs(root):
        groups[tuple(d.get(f) for f in group_fields)].append(d)
    rows = []
    for k, ds in sorted(groups.items(), key=lambda kv: str(kv[0])):
        per_seed: dict[int, tuple[int, int]] = {}
        for d in ds:  # audit BUG-11: two different runs on one seed must not overwrite silently
            v = (int(d["n_successes"]), int(d["n_episodes"]))
            sd = int(d["seed"])
            if sd in per_seed and per_seed[sd] != v:
                raise ValueError(
                    f"{exp} group {k}: seed {sd} has two different runs ({per_seed[sd]} vs {v}); "
                    "add the field that tells them apart to group_fields"
                )
            per_seed[sd] = v
        ci = bootstrap_ci(_episodes(per_seed), n_boot=N_BOOT)
        row = dict(zip(group_fields, k, strict=True))
        row.update(
            {
                "success": ci["mean"],
                "ci_lo": ci["lo"],
                "ci_hi": ci["hi"],
                "n_episodes": ci["n"],
                "n_successes": sum(s for s, _ in per_seed.values()),
                "seeds": " ".join(map(str, sorted(per_seed))),
            }
        )
        nat = natives.get((row["task"], row["planner"]))
        if nat:
            r = retention_ci(per_seed, nat)
            nci = bootstrap_ci(_episodes(nat), n_boot=N_BOOT)
            row.update(
                {
                    "native_success": nci["mean"],
                    "native_n": nci["n"],
                    "retention": r["retention"],
                    "retention_lo": r["lo"],
                    "retention_hi": r["hi"],
                    "retention_paired": r["paired"],
                }
            )
        for extra in ("pixels_seen", "coverage"):
            vals = [d[extra] for d in ds if d.get(extra) is not None]
            if vals:
                row[extra] = sum(vals) / len(vals)
        geo = next((d.get("map_geometry") for d in ds if d.get("map_geometry")), None) or {}
        for g in ("val_residual", "retrieval_top1", "retrieval_gallery", "mknn", "cka"):
            if g in geo:
                row[f"geo_{g}"] = geo[g]
        row["gpu_hours"] = sum(d.get("seconds_total", 0) for d in ds) / 3600
        row["git_shas"] = " ".join(sorted({str(d.get("git_sha", ""))[:7] for d in ds} - {""}))
        rows.append(row)
    return rows


# viewpoints keeps the per-frame reruns (audit BUG-02) apart from the S5 shared-draw runs
# (empty), which share every other field and the seeds.
E2_GROUP_FIELDS = (
    "task",
    "donor",
    "layer",
    "map",
    "map_fit",
    "order",
    "n_glimpses",
    "mode",
    "viewpoints",
    "planner",
)


FLOOR_MAPS = ("random_orthogonal", "shuffled_procrustes")


def geometry_vs_function(rows: list[dict], include_floors: bool = False) -> list[dict]:
    """RQ2: per task and planner, Spearman of each geometry score vs retention across configs.

    Floors are left out by default (audit RSN-02): they sit at zero retention by design and
    anchor the correlation. mKNN and CKA are scores of the raw donor tokens (map-free), retrieval
    and residual of the mapped ones, so only the latter two compare maps of one donor."""
    out = []
    by: dict = defaultdict(list)
    for r in rows:
        if not include_floors and r.get("map") in FLOOR_MAPS:
            continue
        if "retention" in r:
            by[(r["task"], r["planner"])].append(r)
    for (task, planner), rs in sorted(by.items()):
        for g in ("geo_retrieval_top1", "geo_mknn", "geo_cka", "geo_val_residual"):
            pts = [(r[g], r["retention"]) for r in rs if g in r and math.isfinite(r["retention"])]
            if len(pts) >= 3:
                a, b = zip(*pts, strict=True)
                out.append(
                    {
                        "task": task,
                        "planner": planner,
                        "score": g[4:],
                        "spearman": spearman(torch.tensor(a), torch.tensor(b)),
                        "n_configs": len(pts),
                    }
                )
    return out


def summarize_rollout(results: Path = RESULTS) -> list[dict]:
    rows = []
    for d in sorted(_runs(Path(results) / "e1_rollout"), key=lambda d: d["run_id"]):
        cfg = _config(Path(results) / "e1_rollout" / d["run_id"])
        geo = (cfg.get("map_meta") or {}).get("geometry") or {}
        rk = d.get("ranking") or {}
        for i, h in enumerate(d["swapped"]["horizon"]):
            sw_ci = d["swapped_cos_ci95"][i]
            na_ci = d["native_cos_ci95"][i]
            rr = d["mse_ratio_by_horizon"][i]
            # Audit RSN-04/BUG-12: ratio of means (robust to tiny native errors) and the
            # swapped-vs-native divergence, both from the per-window values in metrics.json.
            rom = {}
            sw_s = d["swapped"].get("mse_per_sample")
            na_s = d["native"].get("mse_per_sample")
            if sw_s and na_s:
                rom = ratio_of_means_ci(sw_s[i], na_s[i], n_boot=2000)
            div = d.get("swap_vs_native") or {}
            rows.append(
                {
                    "task": cfg.get("task"),
                    "donor": cfg.get("donor"),
                    "layer": cfg.get("layer"),
                    "map": cfg.get("map"),
                    "horizon": h,
                    "n_windows": d["n_windows"],
                    "cos_swapped": d["swapped"]["cos"][i],
                    "cos_swapped_lo": sw_ci["lo"],
                    "cos_swapped_hi": sw_ci["hi"],
                    "cos_native": d["native"]["cos"][i],
                    "cos_native_lo": na_ci["lo"],
                    "cos_native_hi": na_ci["hi"],
                    "mse_swapped": d["swapped"]["mse"][i],
                    "mse_native": d["native"]["mse"][i],
                    "mse_ratio": rr["mse_ratio"],
                    "mse_ratio_lo": rr["ci95"][0],
                    "mse_ratio_hi": rr["ci95"][1],
                    "mse_ratio_of_means": rom.get("mean"),
                    "mse_ratio_of_means_lo": rom.get("lo"),
                    "mse_ratio_of_means_hi": rom.get("hi"),
                    "swap_vs_native_cos": (div.get("cos") or [None] * (i + 1))[i],
                    "swap_vs_native_mse": (div.get("mse") or [None] * (i + 1))[i],
                    "start_rel_residual": d["start"]["rel_residual"],
                    "rank_spearman": rk.get("spearman"),
                    "rank_top1_agree": rk.get("top1_agree"),
                    "rank_regret": rk.get("regret"),
                    "rank_candidates": rk.get("candidates"),
                    **{
                        f"geo_{g}": geo.get(g)
                        for g in ("val_residual", "retrieval_top1", "mknn", "cka")
                    },
                    "seed": d.get("seed"),
                    "git_sha": str(cfg.get("git_sha", ""))[:7],
                }
            )
    return rows


def _config(run_dir: Path) -> dict:
    import yaml

    p = run_dir / "config.yaml"
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def write_csv(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return path


def quick_plots(exp: str, rows: list[dict], out: Path) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    paths = []
    if exp == "e1_rollout" and rows:
        fig, ax = plt.subplots(figsize=(7, 4))
        series = defaultdict(list)
        for r in rows:
            series[(r["task"], r["donor"], r["layer"], r["map"])].append(
                (r["horizon"], r["mse_ratio"])
            )
        for k, pts in sorted(series.items()):
            pts.sort()
            ax.plot(*zip(*pts, strict=True), marker="o", label=" ".join(map(str, k)))
        ax.set_xlabel("horizon (world-model steps)")
        ax.set_ylabel("MSE swapped / MSE native")
        ax.legend(fontsize=6)
        paths.append(out / "mse_ratio_by_horizon.png")
    elif rows and any("retention" in r for r in rows):
        fig, ax = plt.subplots(figsize=(max(6, 0.35 * len(rows)), 4))
        rs = [r for r in rows if "retention" in r]
        x = range(len(rs))
        y = [r["retention"] for r in rs]
        err = [
            [max(0, r["retention"] - r["retention_lo"]) for r in rs],
            [max(0, r["retention_hi"] - r["retention"]) for r in rs],
        ]
        ax.bar(x, y, yerr=err)
        ax.set_xticks(
            list(x),
            [
                " ".join(
                    str(r.get(k))
                    for k in ("task", "donor", "map", "map_fit", "order", "n_glimpses")
                    if r.get(k) is not None
                )
                for r in rs
            ],
            rotation=90,
            fontsize=6,
        )
        ax.set_ylabel("retention (swapped / native success)")
        paths.append(out / "retention.png")
    if paths:
        fig.tight_layout()
        fig.savefig(paths[0], dpi=120)
        plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("exp", choices=["e1_plan", "e1_rollout", "e2_glimpse"])
    p.add_argument("--results", type=Path, default=RESULTS)
    a = p.parse_args(argv)
    out = a.results / a.exp
    if a.exp == "e1_rollout":
        rows = summarize_rollout(a.results)
        extra = {}
    else:
        fields = ("task", "donor", "layer", "map", "planner")
        if a.exp == "e2_glimpse":
            fields = E2_GROUP_FIELDS
        rows = summarize_plan(a.exp, a.results, group_fields=fields)
        extra = {"geometry_vs_function": geometry_vs_function(rows)} if a.exp == "e1_plan" else {}
    csv_p = write_csv(rows, out / "summary.csv")
    (out / "summary.json").write_text(json.dumps({"rows": rows, **extra}, indent=2, default=str))
    plots = quick_plots(a.exp, rows, out)
    print(f"{len(rows)} rows -> {csv_p}" + "".join(f", {p}" for p in plots))
    for r in extra.get("geometry_vs_function", []):
        print(
            f"RQ2 {r['task']} {r['planner']} {r['score']}: Spearman {r['spearman']:.2f} "
            f"over {r['n_configs']} configs"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
