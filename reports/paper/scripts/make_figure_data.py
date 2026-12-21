# ruff: noqa: E501  (long f-strings that print the numbers quoted in the paper)
"""Build the pgfplots data files and summary numbers of the paper from data/audit/ and data/s5/.

data/audit/ (copied unchanged from the cluster on 20 Dec 2026, SHA256SUMS) holds the rebuilt
planning, rollout and E2 summaries after the audit reruns; data/s5/ still supplies the ADE20K and
pose-probe files, which the audit did not change.

Run from reports/paper/: python3 scripts/make_figure_data.py
Pure standard library (no numpy or scipy), so it runs wherever LaTeX does.
Writes figures/data/*.dat and prints the numbers quoted in the text.
"""

import csv
import json
import math
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "data", "s5")
AUD = os.path.join(ROOT, "data", "audit")
OUT = os.path.join(ROOT, "figures", "data")
os.makedirs(OUT, exist_ok=True)

MAPS = [
    "procrustes",
    "pca_procrustes",
    "ridge",
    "learned_linear",
    "mlp",
    "shuffled_procrustes",
    "random_orthogonal",
]
MAP_X = {m: i for i, m in enumerate(MAPS)}
DONORS = ["dinov3", "siglip2", "vjepa2", "canvit"]
NATIVE = {"pusht": (43, 50), "wall": (30, 50), "point_maze": (49, 50)}


# ---------------------------------------------------------------- statistics
def binom_cdf(k, n, p):
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


def _bisect(f, target, increasing):
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (f(mid) < target) == increasing:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def clopper_pearson(k, n, alpha=0.05):
    """Exact 95% interval by bisection on the binomial CDF."""
    lower = 0.0 if k == 0 else _bisect(lambda p: 1 - binom_cdf(k - 1, n, p), alpha / 2, True)
    upper = 1.0 if k == n else _bisect(lambda p: binom_cdf(k, n, p), alpha / 2, False)
    return lower, upper


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for t in range(i, j + 1):
            r[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    va = math.sqrt(sum((x - ma) ** 2 for x in ra))
    vb = math.sqrt(sum((y - mb) ** 2 for y in rb))
    return cov / (va * vb) if va and vb else float("nan")


def write(name, header, rows):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(" ".join(header) + "\n")
        for r in rows:
            f.write(" ".join(str(x) for x in r) + "\n")


# ---------------------------------------------------------------- E1 planning
plan_all = list(csv.DictReader(open(os.path.join(AUD, "e1_plan", "summary.csv"))))
# The E1 grid: four donors, seven maps, final layer. Controls (other donors, noise, own_wm,
# wm_linear, cross-domain maps, middle layers) are printed in their own section below.
plan = [r for r in plan_all if r["donor"] in DONORS and r["map"] in MAPS and r["layer"] == "-1"]
cem = [r for r in plan if r["planner"] == "cem"]

print("== E1 open-loop CEM: k/n, success, 95% Clopper-Pearson, retention [boot] ==")
for task in ["pusht", "wall", "point_maze"]:
    k0, n0 = NATIVE[task]
    lo, hi = clopper_pearson(k0, n0)
    print(f"{task} native {k0}/{n0} {k0 / n0:.2f} [{lo:.2f}, {hi:.2f}]")
    for d in DONORS:
        rows = []
        for r in cem:
            if r["task"] != task or r["donor"] != d:
                continue
            k, n = int(r["n_successes"]), int(r["n_episodes"])
            lo, hi = clopper_pearson(k, n)
            ret = float(r["retention"])
            print(
                f"  {d:8s} {r['map']:20s} {k:2d}/{n} {k / n:.2f} [{lo:.2f}, {hi:.2f}]"
                f"  ret {ret:.2f} [{float(r['retention_lo']):.2f}, {float(r['retention_hi']):.2f}]"
            )
            rows.append(
                (MAP_X[r["map"]], f"{k / n:.3f}", f"{k / n - lo:.3f}", f"{hi - k / n:.3f}", n)
            )
        rows.sort()
        if rows:
            write(f"e1_{task}_{d}.dat", ["x", "y", "eminus", "eplus", "n"], rows)

for r in plan:
    if r["planner"] != "cem":
        k, n = int(r["n_successes"]), int(r["n_episodes"])
        lo, hi = clopper_pearson(k, n)
        print(
            f"MPC {r['task']} {r['donor']} {r['map']} {k}/{n} [{lo:.2f}, {hi:.2f}] ret {float(r['retention']):.2f}"
        )
for k, n in [(44, 50), (48, 50)]:
    lo, hi = clopper_pearson(k, n)
    print(f"native MPC {k}/{n} [{lo:.2f}, {hi:.2f}]")
print(
    "0/20 upper",
    round(clopper_pearson(0, 20)[1], 3),
    " 0/50 upper",
    round(clopper_pearson(0, 50)[1], 3),
)

# ---------------------------------------------------------------- RQ2 scatter and Spearman
print("\n== RQ2: Spearman of geometric scores with planning success ==")
for task in ["pusht", "wall", "point_maze"]:
    rows = [r for r in cem if r["task"] == task]
    succ = [float(r["success"]) for r in rows]
    for key in ["geo_retrieval_top1", "geo_val_residual", "geo_mknn", "geo_cka"]:
        vals = [round(float(r[key]), 6) for r in rows]
        print(
            f"  {task:10s} {key:20s} pooled n={len(rows)} rho={spearman(vals, succ):+.2f}", end=""
        )
        within = []
        for d in ["dinov3", "siglip2"]:
            sub = [(round(float(r[key]), 6), float(r["success"])) for r in rows if r["donor"] == d]
            within.append(
                f"{d} n={len(sub)} {spearman([a for a, _ in sub], [b for _, b in sub]):+.2f}"
            )
        print("  within: " + ", ".join(within))
    out = []
    for r in rows:
        mk = {
            "procrustes": 0,
            "pca_procrustes": 1,
            "ridge": 2,
            "learned_linear": 3,
            "mlp": 4,
            "shuffled_procrustes": 5,
            "random_orthogonal": 6,
        }[r["map"]]
        out.append(
            (
                r["geo_retrieval_top1"],
                r["geo_val_residual"],
                r["success"],
                mk,
                DONORS.index(r["donor"]),
            )
        )
    write(f"rq2_{task}.dat", ["retrieval", "residual", "success", "map", "donor"], out)

# ---------------------------------------------------------------- readouts side by side
ade = {
    r["config"]: r
    for r in json.load(open(os.path.join(SRC, "e1_probe_ade20k_metrics.json")))["rows"]
}
pose = {
    r["config"]: r
    for r in json.load(open(os.path.join(SRC, "e1_state_probe_pusht_metrics.json")))["rows"]
}
print(
    "\n== readouts: segmentation retention, pose in-tolerance retention, PushT planning retention =="
)
gf = []
x = 0
for d in ["dinov3", "siglip2"]:
    for m in ["procrustes", "ridge", "random_orthogonal"]:
        c = f"{d}/{m}"
        pr = [r for r in cem if r["task"] == "pusht" and r["donor"] == d and r["map"] == m][0]
        seg, pos, pl = (
            float(ade[c]["retention"]),
            float(pose[c]["retention"]),
            float(pr["retention"]),
        )
        print(f"  {c:28s} seg {seg:.3f} pose {pos:.3f} plan {pl:.2f}")
        gf.append((x, f"{seg:.3f}", f"{pos:.3f}", f"{pl:.3f}"))
        x += 1
write("geomfunc.dat", ["x", "seg", "pose", "plan"], gf)

# ---------------------------------------------------------------- rollouts
roll_all = list(csv.DictReader(open(os.path.join(AUD, "e1_rollout", "summary.csv"))))
roll = [r for r in roll_all if r["seed"] == "0" and r["layer"] == "-1"]
g = defaultdict(dict)
for r in roll:
    g[(r["task"], r["donor"], r["map"])][int(r["horizon"])] = r
print("\n== rollouts: ratio k=1 -> last, start residual, ranking Spearman, top-1 ==")
rising = []
for key, v in sorted(g.items()):
    hs = sorted(v)
    a, b = float(v[hs[0]]["mse_ratio"]), float(v[hs[-1]]["mse_ratio"])
    if b > a:
        rising.append(
            (key, a, b, float(v[hs[-1]]["mse_ratio_lo"]), float(v[hs[-1]]["mse_ratio_hi"]))
        )
for task in ["pusht", "wall"]:
    for m in MAPS:
        k = (task, "dinov3", m)
        rows = [
            (
                h,
                v["mse_ratio"],
                f"{float(v['mse_ratio']) - float(v['mse_ratio_lo']):.4f}",
                f"{float(v['mse_ratio_hi']) - float(v['mse_ratio']):.4f}",
            )
            for h, v in sorted(g[k].items())
        ]
        write(f"roll_{task}_dinov3_{m}.dat", ["k", "ratio", "eminus", "eplus"], rows)
    rk = []
    for m in MAPS:
        row = [MAP_X[m]]
        for d in DONORS:
            row.append(g[(task, d, m)][1]["rank_spearman"])
        rk.append(row)
    write(f"rank_{task}.dat", ["x"] + DONORS, rk)
print("cells whose ratio rises from k=1 to the last horizon:")
for key, a, b, lo, hi in rising:
    print(f"  {key} {a} -> {b} [{lo}, {hi}]")
n_cells = len(g)
print(f"{len(rising)} of {n_cells} cells rise")
sp_succ = []
for r in cem:
    if r["task"] in ("pusht", "wall") and (r["task"], r["donor"], r["map"]) in g:
        sp_succ.append(
            (
                float(g[(r["task"], r["donor"], r["map"])][1]["rank_spearman"]),
                float(r["success"]),
                r["task"],
            )
        )
for task in ["pusht", "wall"]:
    s = [(a, b) for a, b, t in sp_succ if t == task]
    print(
        f"ranking Spearman vs planning success, {task}: n={len(s)} rho={spearman([a for a, _ in s], [b for _, b in s]):+.2f}"
    )
    s = [
        (float(g[(r["task"], r["donor"], r["map"])][1]["start_rel_residual"]), float(r["success"]))
        for r in cem
        if r["task"] == task and (r["task"], r["donor"], r["map"]) in g
    ]
    print(
        f"start residual vs success, {task}: rho={spearman([a for a, _ in s], [b for _, b in s]):+.2f}"
    )
for task in ["pusht", "wall", "point_maze"]:
    for d in DONORS:
        order = sorted(MAPS, key=lambda m: -float(g[(task, d, m)][1]["rank_spearman"]))
        print(f"  rank order {task} {d}: {order}")

# ---------------------------------------------------------------- E2
e2_all = list(csv.DictReader(open(os.path.join(AUD, "e2_glimpse", "summary.csv"))))


def e2_valid(r):
    """Audit BUG-02: random and C2F (t >= 2) rows are valid only with per-frame viewpoints."""
    t = int(r["n_glimpses"])
    if r["order"] == "random" or (r["order"] == "c2f" and t >= 2):
        return r["viewpoints"] == "per_frame"
    return True


e2 = [r for r in e2_all if e2_valid(r)]
print("\n== E2 (per-t maps, t=1 for c2f/eg_c2f is the shared E1 CanViT map) ==")
curves = defaultdict(list)
for r in e2:
    t, k, n = int(r["n_glimpses"]), int(r["n_successes"]), int(r["n_episodes"])
    if n != 50:
        continue
    if r["map_fit"] == "per_t" or (t == 1 and r["order"] in ("c2f", "eg_c2f")):
        lo, hi = clopper_pearson(k, n)
        curves[(r["task"], r["order"])].append(
            (
                t,
                f"{float(r['pixels_seen']):.3f}",
                f"{k / n:.3f}",
                f"{k / n - lo:.3f}",
                f"{hi - k / n:.3f}",
                k,
            )
        )
for key, rows in sorted(curves.items()):
    rows.sort()
    write(f"e2_{key[0]}_{key[1]}.dat", ["t", "px", "y", "eminus", "eplus", "k"], rows)
    print(
        " ",
        key,
        [
            (t, f"{k}/50", y, f"[{float(y) - float(em):.2f}, {float(y) + float(ep):.2f}]")
            for t, _, y, em, ep, k in rows
        ],
    )
for r in e2:
    if int(r["n_episodes"]) == 20:
        k, n = int(r["n_successes"]), 20
        lo, hi = clopper_pearson(k, n)
        print(
            f"  pilot {r['task']} {r['map_fit'] or 't1-map'} {r['order']} t={r['n_glimpses']} {k}/20 [{lo:.2f}, {hi:.2f}]"
        )

# ---------------------------------------------------------------- RQ2 without floors
print("\n== RQ2 without the two floors (real maps only) ==")
real = [r for r in cem if r["map"] not in ("shuffled_procrustes", "random_orthogonal")]
for task in ["pusht", "wall"]:
    rows = [r for r in real if r["task"] == task]
    s = [float(r["success"]) for r in rows]
    for key in ["geo_retrieval_top1", "geo_val_residual"]:
        v = [float(r[key]) for r in rows]
        within = [
            f"{d} n={sum(r['donor'] == d for r in rows)} "
            f"{spearman([float(r[key]) for r in rows if r['donor'] == d], [float(r['success']) for r in rows if r['donor'] == d]):+.2f}"
            for d in ["dinov3", "siglip2"]
        ]
        print(
            f"  {task} {key} pooled n={len(rows)} rho={spearman(v, s):+.2f}  within: {', '.join(within)}"
        )
    # donor-level scores against each donor's ridge success (the one map every donor has)
    best = {
        d: float([r for r in rows if r["donor"] == d and r["map"] == "ridge"][0]["success"])
        for d in DONORS
    }
    for key in ["geo_mknn", "geo_cka"]:
        lvl = {d: float([r for r in rows if r["donor"] == d][0][key]) for d in DONORS}
        print(
            f"  {task} {key} per donor { ({d: round(lvl[d], 3) for d in DONORS}) } "
            f"vs ridge success {best}: rho={spearman([lvl[d] for d in DONORS], [best[d] for d in DONORS]):+.2f} (n=4)"
        )

# ---------------------------------------------------------------- E1 table body
NAMES = {
    "procrustes": "rotation",
    "pca_procrustes": "PCA-$k$",
    "ridge": "ridge",
    "learned_linear": "learned linear",
    "mlp": "MLP",
    "shuffled_procrustes": "shuffled (floor)",
    "random_orthogonal": "random (floor)",
}
DNAMES = {
    "dinov3": r"\dinothree{}",
    "siglip2": r"\siglip{}",
    "vjepa2": r"\vjepa{}",
    "canvit": r"\canvit{} $t{=}1$",
}
idx = {(r["task"], r["donor"], r["map"], r["planner"]): r for r in plan}


def cell(task, d, m, planner="cem", ret=True):
    r = idx.get((task, d, m, planner))
    if r is None:
        return "--" if not ret else "-- & --"
    k, n = r["n_successes"], r["n_episodes"]
    if not ret:
        return f"{k}/{n}"
    return (
        f"{k}/{n} & {float(r['retention']):.2f} "
        f"[{float(r['retention_lo']):.2f}, {float(r['retention_hi']):.2f}]"
    )


lines = []
for d in DONORS:
    maps = [m for m in MAPS if ("pusht", d, m, "cem") in idx]
    for i, m in enumerate(maps):
        lead = rf"\multirow{{{len(maps)}}}{{*}}{{{DNAMES[d]}}}" if i == 0 else ""
        lines.append(
            f"{lead} & {NAMES[m]} & {cell('pusht', d, m)} & {cell('wall', d, m)} & "
            f"{cell('point_maze', d, m, ret=False)} \\\\"
        )
    lines.append(r"\midrule")
lines.append(
    rf"\dinothree{{}} & ridge, MPC & {cell('pusht', 'dinov3', 'ridge', 'mpc_cem')} & "
    rf"{cell('wall', 'dinov3', 'ridge', 'mpc_cem')} & -- \\"
)
with open(os.path.join(OUT, "tab_e1_body.tex"), "w") as f:
    f.write("% Generated by scripts/make_figure_data.py from data/audit/e1_plan/summary.csv.\n")
    f.write("\n".join(lines) + "\n")
print("wrote tab_e1_body.tex")

# ---------------------------------------------------------------- RQ2 bootstrap over configurations
import random  # noqa: E402


def boot_spearman(pairs, n_boot=10000, seed=0):
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        s = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        a, b = [x for x, _ in s], [y for _, y in s]
        if len(set(a)) > 1 and len(set(b)) > 1:
            vals.append(spearman(a, b))
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


print("\n== RQ2 bootstrap (10,000 resamples of configurations, percentile 95%) ==")
for label, keep in [
    ("all maps", lambda r: True),
    ("real maps", lambda r: r["map"] not in ("shuffled_procrustes", "random_orthogonal")),
]:
    for tasks in [("pusht",), ("wall",), ("pusht", "wall")]:
        rows = [r for r in cem if r["task"] in tasks and keep(r)]
        for key in ["geo_retrieval_top1", "geo_val_residual"]:
            pairs = [(float(r[key]), float(r["retention"])) for r in rows]
            rho = spearman([a for a, _ in pairs], [b for _, b in pairs])
            lo, hi = boot_spearman(pairs)
            print(
                f"  {label:9s} {'+'.join(tasks):10s} {key:20s} n={len(pairs)} rho={rho:+.2f} [{lo:+.2f}, {hi:+.2f}]"
            )


# ---------------------------------------------------------------- controls (15-17 Dec block)
print("\n== controls: every e1_plan row outside the E1 grid ==")
for r in plan_all:
    if r in plan:
        continue
    k, n = int(r["n_successes"]), int(r["n_episodes"])
    lo, hi = clopper_pearson(k, n)
    print(
        f"  {r['task']:6s} {r['donor']:13s} L{r['layer']:>2s} {r['map']:28s} {r['planner']:7s} {k:2d}/{n} "
        f"{k / n:.2f} [{lo:.2f}, {hi:.2f}] ret {float(r['retention']):.2f} "
        f"[{float(r['retention_lo']):.2f}, {float(r['retention_hi']):.2f}] res {r['geo_val_residual'][:5]} "
        f"top1 {r['geo_retrieval_top1'][:5]} seeds {r['seeds'].split()[0]}-{r['seeds'].split()[-1]}"
    )
print("\n== E2 S5 rows dropped by the audit filter (shared viewpoint draw) ==")
for r in e2_all:
    if not e2_valid(r):
        print(
            f"  {r['task']} {r['order']} t={r['n_glimpses']} {r['n_successes']}/{r['n_episodes']}"
        )
print("\n== E2 floor (the t=8 floor used the S5 shared viewpoint draw) ==")
for r in e2_all:
    if r["map"] == "shuffled_procrustes":
        k, n = int(r["n_successes"]), int(r["n_episodes"])
        lo, hi = clopper_pearson(k, n)
        print(
            f"  {r['task']} {r['order']} t={r['n_glimpses']} {r['map_fit'] or 't1'} {k}/{n} [{lo:.2f}, {hi:.2f}]"
        )


# ---------------------------------------------------------------- appendix: run index
def tex_name(x):
    return x.replace("_", r"\_").replace("@", r"\,@\,").replace("+", r"\,+\,")


lines = []
for r in sorted(
    plan_all, key=lambda r: (r["task"], r["donor"], r["layer"], r["map"], r["planner"])
):
    sd = r["seeds"].split()
    lines.append(
        f"{tex_name(r['task'])} & {tex_name(r['donor'])} & {'final' if r['layer'] == '-1' else r['layer']} & "
        f"{tex_name(r['map'])} & {'MPC' if r['planner'] != 'cem' else 'CEM'} & {sd[0]}--{sd[-1]} & "
        f"{r['n_successes']}/{r['n_episodes']} & {r['geo_val_residual'][:5] or '--'} & "
        f"{r['geo_retrieval_top1'][:5] or '--'} & {float(r['gpu_hours']):.2f} & "
        f"\\texttt{{{' '.join(sorted(set(r['git_shas'].split())))[:23]}}} \\\\"
    )
for r in sorted(e2, key=lambda r: (r["task"], r["order"], int(r["n_glimpses"]), r["map"])):
    if int(r["n_episodes"]) != 50 and r["map"] != "shuffled_procrustes":
        continue
    sd = r["seeds"].split()
    lines.append(
        f"{tex_name(r['task'])} & canvit & E2 {tex_name(r['order'])} $t{{=}}{r['n_glimpses']}$ & "
        f"{tex_name(r['map'])} & CEM & {sd[0]}--{sd[-1]} & {r['n_successes']}/{r['n_episodes']} & "
        f"{r['geo_val_residual'][:5] or '--'} & {r['geo_retrieval_top1'][:5] or '--'} & "
        f"{float(r['gpu_hours']):.2f} & \\texttt{{{' '.join(sorted(set(r['git_shas'].split())))[:23]}}} \\\\"
    )
with open(os.path.join(OUT, "tab_runs_body.tex"), "w") as f:
    f.write(
        "% Generated by scripts/make_figure_data.py from data/audit/{e1_plan,e2_glimpse}/summary.csv.\n"
    )
    f.write("\n".join(lines) + "\n")
print(f"wrote tab_runs_body.tex ({len(lines)} rows)")
