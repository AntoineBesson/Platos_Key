# S5 results for the S6 results pass (copied 7 Dec 2026)

Reference copies of every file are on Antoine's PC at C:\tmp\pkw_results_20261207\. If a value here differs, the PC copy wins.

| File | What it is |
|---|---|
| e1_plan_summary.csv | results/e1_plan/summary.csv, full, 56 rows. Open-loop CEM (seeds 99-108 x 5 eps) and the mpc_best phase. |
| e2_glimpse_summary.csv | results/e2_glimpse/summary.csv, full, 29 rows, rebuilt on d7cbced. map_fit=per_t are the per-(order,t) maps; empty map_fit are the t1-map pilot (20 eps) and the shared t=1 rows (c2f and eg_c2f t=1 are the same canvas). |
| e1_rollout_compact.csv | Shortened results/e1_rollout/summary.csv (full: 812 rows, 28 cols, on the PC). Last layer, horizons 1/5/10 (Wall stops at 5), 14 columns, 4 significant figures, seed 0, 200 windows per cell. mse_ratio = swapped MSE / native MSE. |
| e1_probe_ade20k_metrics.json | ADE20K segmentation probe (DINOv2 linear probe on mapped tokens), full rows. |
| e1_state_probe_pusht_metrics.json | PushT pose probe, rows only (map_meta block left out; on the PC). |

Notes:
- PointMaze is uninformative for planning: the shuffled floor succeeds there.
- GPU hours per phase (P100-equivalent where mixed): smoke 0.8, E1 week-3 44.9, probes ~0.77, more_donors 19.5, E2 pilots ~6.3 + 6.0, rollouts all_maps 8.2, map_ablation 40.4, mpc_best 8.9, E2 orders 50.2.
- Not run: middle-layer rollouts, pose probe --mapped-own, the report-review controls (paper section 4.7).
