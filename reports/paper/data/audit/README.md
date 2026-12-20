Audit-rerun data copied unchanged from the cluster (~/pkw/results, code 16f346e / 25332eb), 20 Dec 2026.
- e1_plan, e1_rollout, e2_glimpse: rebuilt summaries (own_wm, noise controls, `@ade20k` cross-domain and the E2 shuffled_procrustes floor are rows there).
- e1_mask_probe, ade_pose_probe (job 1158579), e3_full, e3_calibration: metrics.json + config.yaml.
- xdomain (job 1158574): it writes only fitted maps (.pt), no metrics; its log is kept, its planning results are the `@ade20k` rows of e1_plan.
- own_wm_dinov2, own_wm_dinov3: timing.json of the half-epoch predictor training.
- gpu_hours.csv: sacct since 15 Dec.
