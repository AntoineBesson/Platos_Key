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
- Not run as of 7 Dec morning: middle-layer rollouts, pose probe --mapped-own (both added below, 7 Dec evening); the report-review controls (paper section 4.7) were run from 15 Dec.
- Audit, 17 Dec 2026: every vjepa2 row (e1_plan, e1_rollout) is invalid (RoPE grid of 16 on a 14 x 14 input); e2_glimpse random and c2f t >= 2 rows used one fixed viewpoint sequence for every start frame; in e2_glimpse_summary.csv the wall random t = 2 geo_val_residual equals the pusht one to 16 digits and needs checking against the PC copy.

Added 7 Dec evening:
- e1_state_probe_mapped_own.csv: PushT pose probe with a readout retrained on each map's output (job 1140068, 0.7 GPU h, seed 0, 1000 test frames). Full metrics.json on the PC: results/e1_state_probe/pusht_s0_20261207-165224/ (rows named <encoder>/<map>/retrained_probe).
- e1_rollout_layers.csv: middle-layer rollouts (jobs 1140076/1140077, 2.3 GPU h), PushT, mse_ratio at steps 1/5/10, 2 significant figures, layer -1 = final layer. Full rows (layer 6, 8, 10) in the PC's rebuilt results/e1_rollout/summary.csv.
