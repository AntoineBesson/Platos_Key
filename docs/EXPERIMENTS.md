# Experiment log

Append-only. One line per run. No number without its config, git SHA, seed and episode count.

| Date | Exp | Run id | Config | Git SHA | Seed | Episodes | Key result | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-11-30 | cache | 20261130-202859_pusht_fit | `cache_features.py --env pusht --split fit --encoders dinov2 siglip2 vjepa2 canvit --layers final --dtype fp32` | 42dd2d8 | 0 | 5,000 frames | 0.72 GB DINOv2, 1.5 GB SigLIP 2, 2.0 GB V-JEPA 2, 2.0 GB CanViT; no grid resizing | Cluster P100, 10 min. fp32 compute (CanViT fails in fp16), stored fp16 |
| 2026-11-30 | cache | 20261130-212038_pusht_fit | same, `--encoders dinov3` | df5113f | 0 | 5,000 frames | 1.4 GB DINOv3 | Cluster P100, 2.5 min |
| 2026-11-30 | e0 | identity_{pusht,wall,point_maze} | `pkw.wm.check_identity` on each released checkpoint | 57e0e62, 9ca41fc | n/a | 1 val trajectory | identity swap vs native: encode rel. error 2.5e-6 (PushT), 2.6e-3 (Wall), 2.7e-6 (PointMaze); 5-step rollout 1.1e-6, 1.3e-3, 1.0e-6 | Wall frames are upsampled to 224 px, so the uint8 round trip of the swap path is not exact there |
| 2026-11-30 | e0 | pusht/cem | `plan.yaml planner=cem goal_source=dset goal_H=5` (open loop, paper Table 8), 10 runs of 5 episodes | 42dd2d8, 9ca41fc | 99 to 108 | 50 | success 0.86 [0.76, 0.94] (43/50); paper 0.86 | P100, 196 s/episode, 2.7 GPU h |
| 2026-12-01 | e0 | pusht/mpc_cem | `plan_pusht.yaml` + `planner.max_iter=5`, 10 runs of 5 episodes | ec3d23b | 99 to 108 | 50 | success 0.88 [0.78, 0.96] (44/50); paper 0.90 | RTX 3090, 357 s/episode, 5.0 GPU h. Seeds 103 and 108 first hit a 55 min limit and were rerun with 1h40. Round cap: deviation, see DECISIONS |
| 2026-11-30 | e0 | wall/mpc_cem | `plan_wall.yaml` (seeds 105, 106 with `planner.max_iter=5`), 10 runs of 5 | 7d605c3 | 99 to 108 | 50 | success 0.96 [0.90, 1.00] (48/50); paper 0.96 | P100, 66 s/episode. Uncapped runs all ended within 2 rounds, so the cap changes nothing for them |
| 2026-11-30 | e0 | wall/cem | `plan.yaml planner=cem goal_source=random_state goal_H=5`, 10 runs of 5 | 7d605c3, ec3d23b | 99 to 108 | 50 | success 0.60 [0.46, 0.74] (30/50); paper 0.74 | P100, 76 s/episode. 14 points under the paper; the paper does not give the open-loop Wall setup |
| 2026-11-30 | e0 | point_maze/mpc_cem | `plan_point_maze.yaml`, 10 runs of 5 | 7d605c3, df5113f | 99 to 108 | 50 | success 1.00 [1.00, 1.00] (50/50); paper 0.98 | P100, 102 s/episode, all within 2 rounds. mujoco-py built in user space (scripts/cluster/setup_mujoco.sh) |
| 2026-11-30 | e0 | point_maze/cem | `plan.yaml planner=cem goal_source=random_state goal_H=5`, 10 runs of 5 | ec3d23b | 99 to 108 | 50 | success 0.98 [0.94, 1.00] (49/50); paper 0.80 | P100, 117 s/episode |

E0 settings shared by every row above: DINO-WM at 0a9492f, released checkpoints, pkw env (Python 3.12, torch 2.14.1+cu126), predictor attention run in batch chunks of 64 and CEM's repeated start frame encoded once (`DedupEncoder`); both compute the same function. Intervals are 95% percentile bootstraps over episodes. Episodes come from 10 seeds of 5 episodes each instead of one seed of 50 (jobs under an hour); `python -m pkw.wm.e0_summary` pools them.
