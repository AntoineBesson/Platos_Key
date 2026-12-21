# Status

One block per session. Each session updates its own block at the end of every run: done, blocked, next, GPU hours.

## S0 Bootstrap

- Done (30 Nov 2026): scaffold, `pyproject.toml` (uv, Python 3.11, cpu and cu124 extras), `src/pkw/types.py`, CLAUDE.md, docs files, CI (ruff + pytest on CPU), contract tests.
- Blocked: nothing.
- Not done, handed to S3: `third_party/dino_wm` submodule. Add it with
  `git submodule add https://github.com/gaoyuezhou/dino_wm third_party/dino_wm`, then check out and record the commit you reproduce with.
- GPU hours: 0.

## S1 Encoders

- Done (30 Nov 2026, CPU only, no weights downloaded):
  - `src/pkw/encoders/`: wrappers for DINOv2 (recipient, torch.hub exactly as DINO-WM loads it), DINOv3 ViT-B/16, SigLIP 2 B/16 (224 px checkpoint), V-JEPA 2 ViT-L (each frame duplicated into a static 2-frame clip) and CanViT-B (one full-scene 128 px glimpse, canvas read on the recipient grid). `build_encoder(name)` picks one by short name.
  - Every wrapper returns `dict[layer, TokenGrid]` with tokens `[B, 14, 14, D]` float32. Layer `-1` is the final output after the model's final norm; layers `0..depth-1` are raw block outputs. CLS goes in `cls` where the model has one; registers are dropped. Input resolution is `grid x patch` (224 px for the patch-16 donors), so no token resizing happens by default; if it does, a warning is logged and `encoder.matcher.resized` is set.
  - `scripts/cache_features.py`: fp16 safetensors at `cache/{model_id}/layer{L}/{env}/{split}.safetensors` with `tokens`, `cls`, `frame_ids` (episode, t) and metadata (git SHA, seed, grid). Fit and val come from disjoint DINO-WM *training* episodes (seed 0, 10% of episodes to val, every 5th frame, fit capped at 5,000 frames, val at 1,000). The split is saved once to `cache/splits/{env}_seed{seed}.json` and reused by every encoder. Each run writes `results/cache/{run_id}/config.yaml` and `metrics.json`.
  - Tests (`tests/encoders/`) on tiny random-init backbones: shapes, dtype, grid match, determinism, batch independence, register and CLS handling, the static V-JEPA 2 clip, the resize-and-warn path, and the DINOv2 final layer matching DINO-WM's transform + `forward_features` path (max abs error under 1e-5 on the tiny model). Result on Python 3.12: 60 passed, 6 skipped (real-weight tests).
- S1 reading of the DINO-WM recipient, from its code at `main` (for S3 to confirm against the checkpoint config in E0): `dinov2_vits14` via torch.hub, feature key `x_norm_patchtokens` (patch tokens only, after the final norm, no CLS, no registers), 384 dims. Frames are divided by 255, `Resize(224)`, `CenterCrop(224)`, `Normalize(mean 0.5, std 0.5)` (not ImageNet stats), then resized to `(224 // 16) * 14 = 196` px, so the grid is **14 x 14** (not 16 x 16 as the handoff's cache estimate assumed). The wrappers fall back to this grid while `configs/recipient.yaml` still says TODO.
- Outside S1's directories, flagged for the integrator: `pyproject.toml` gains `transformers>=4.56`, `av>=12` and `torchvision` in both torch extras (same index mapping as torch). torchvision is only used by tests that replay DINO-WM's transforms.
- Python moved to 3.12 (Antoine's decision, 30 Nov 2026) so `canvit-pytorch` installs: `requires-python`, `.python-version`, ruff target, CLAUDE.md; `canvit-pytorch>=0.2.1,<0.3` is a main dependency and torch is now >= 2.9 (canvit's floor). The CanViT wrapper still imports it lazily.
- Not done, needs the GPU machine tonight (weights from Hugging Face and torch.hub, which this cloud container cannot reach):
  1. `PKW_WEIGHTS=1 uv run pytest -q tests/encoders/test_weights.py`: DINOv2 wrapper vs DINO-WM's own encoder within 1e-3, plus real dims (384, 768, 768, 1024, 1024) and grid for all five. DINOv3 is gated: accept the license on Hugging Face and `huggingface-cli login` first.
  2. Fit-split cache for PushT, once S3 has the dataset: `uv run python scripts/cache_features.py --env pusht --data-dir $DATASET_DIR/pusht_noise --split fit --encoders dinov2 dinov3 siglip2 vjepa2 --layers final --device cuda --dtype fp16`. Size at 14 x 14, fp16, 5,000 frames, final layer: about 0.75 GB (DINOv2), 1.5 GB each (DINOv3, SigLIP 2), 2 GB (V-JEPA 2), 2 GB (CanViT). `--layers mid` adds every second block from the middle. Log the run in docs/EXPERIMENTS.md.
- Next: run the two steps above (add `canvit` to `--encoders`); then val-split caches.
- GPU hours: 0.

## S2 Alignment

- Done (30 Nov 2026), CPU only, 0 GPU hours:
  - `src/pkw/align/`: `ProcrustesScale`, `PCAProcrustes(k)`, `Ridge` with `select_ridge_alpha` (alpha picked on val), `LearnedLinear`, `MLP` (2 layers), `RandomOrthogonal`, `ShuffledProcrustes` (token or whole-frame shuffle). All follow `LatentMap`; `load_map(state_dict)` rebuilds any of them for `results/maps/`.
  - Closed-form maps fit from streamed float64 statistics (`CrossStats`), so n over 1M tokens never forms an n x d centered matrix. Timing on this CPU container: 300k tokens, 768 to 384 dims, fp16 input, 6.1 s.
  - `grid_to_pairs` and `apply_to_grid` turn TokenGrids into fit pairs and back.
  - `src/pkw/metrics/`: retrieval top-1 (returns gallery size and chance), mKNN (k = 10), linear CKA (streamed), relative residual, rollout cosine and MSE per horizon with per-sample values for bootstrapping, action ranking (Spearman, Kendall, top-1 agreement, normalised regret), `bootstrap_ci`, `spearman`, `kendall_tau`, `retention`.
  - Tests: 39 new (42 total) pass in about 6 s. Rotation and scale are recovered within 1e-4 without noise for d_s = d_t, d_s < d_t and d_s > d_t.
- Decisions taken (see docs/DECISIONS.md): default scale is ||Y~|| / ||X~ R||, which equals the Hazy ratio when d_s <= d_t; added an action-ranking metric for E1.
- Blocked: nothing.
- Next (S5): pick ridge alpha and PCA k on val with `select_ridge_alpha` and the residual metric; pass `group_size = H * W` to `ShuffledProcrustes` for the frame-level control; feed `action_ranking` the latent goal cost of the same K CEM candidates under native and swapped starts.
- No experiment runs yet, so no line in docs/EXPERIMENTS.md.

## S3 World model

- Done (30 Nov 2026, branch `feat/wm`):
  - `third_party/dino_wm` submodule pinned at `0a9492f` (DINO-WM `main`, the commit with the plan configs for the released checkpoints).
  - `uv.lock` committed. New `wm` extra with DINO-WM's planning deps (gym 0.23.1, pymunk 6.8.0, hydra, decord, ...): `uv sync --extra cu126 --extra wm`.
  - `src/pkw/wm/`: `dinowm.py` runs DINO-WM's own `planning_main` from the pkw env with four shims and no edit to the submodule (docs/DECISIONS.md); `adapter.py` has `DinoWM` (`WorldModel`: `encode_native`, `rollout`, `plan`), `SwappedEncoder(donor, map)`, `IdentityMap` and `swap_encoder`; `e0.py` is the E0 entry point; `check_identity.py` checks the identity swap on the real checkpoint.
  - `configs/recipient.yaml` filled from the three checkpoints: `dinov2_vits14`, `x_norm_patchtokens`, 384 dims, 224 px frames resized to 196 px, 14 x 14 grid, mean/std 0.5, patch tokens only. S1's reading is confirmed.
  - Tests (`tests/wm/`, CPU, tiny modules, the real `VWorldModel` from the submodule): identity swap equals the native latents and the native rollout within 1e-5. Full suite: 112 passed, 6 skipped.
  - Cluster: everything runs on Antoine's Slurm cluster (docs/cluster.md), data and checkpoints are in `~/pkw_data`.
- E0 reproduced (docs/EXPERIMENTS.md, 50 episodes each, 95% intervals): PushT open-loop CEM 0.86 [0.76, 0.94] (paper 0.86), PushT MPC 0.88 [0.78, 0.96] (paper 0.90), Wall MPC 0.96 (0.96), Wall CEM 0.60 [0.46, 0.74] (0.74), PointMaze MPC 1.00 (0.98), PointMaze CEM 0.98 (0.80). All within 10 points except Wall open-loop (14 under, interval reaches the paper), so the E0 kill rule does not fire. Time per episode: PushT 196 s (CEM, P100) and 357 s (MPC, RTX 3090); Wall 66 to 76 s; PointMaze about 110 s (P100).
- Done for S1 on the cluster: `PKW_WEIGHTS=1 pytest tests/encoders/test_weights.py` 6 passed (DINOv2 matches DINO-WM within 1e-3; DINOv3, SigLIP 2, V-JEPA 2, CanViT dims and grid). PushT fit-split cache for all five encoders, final layer, 5,000 frames (`~/pkw/cache` on the cluster, 7.5 GB).
- PointMaze: mujoco-py 2.1 is built in user space on the cluster (`scripts/cluster/setup_mujoco.sh`, `--extra maze`); rerun it after any env sync.
- Note for S1: CanViT fails with `--dtype fp16` (`vpe` frequencies stay fp32); the cache was built with `--dtype fp32` compute and fp16 storage.
- Note for S2: on GPU, `tests/test_align.py::test_learned_linear_converges_to_known_map` fails with a cuda/cpu device mismatch at `src/pkw/metrics/geometry.py:87`; it passes on CPU.
- Next (S5, E1): `SwappedEncoder(build_encoder(donor), latent_map)` passed as `encoder=` to `pkw.wm.dinowm.run_plan` (or `DinoWM.plan`) plans with a donor; `DinoWM.rollout` gives open-loop latents from a mapped start.
- GPU hours: about 14 (E0 12.8 on P100 and RTX 3090, caches 0.2, tests and failed tries the rest).

## S4 Active vision

- Done (1 Dec 2026, CPU only, 0 GPU hours):
  - `src/pkw/active/`: `GlimpseCanvas` builds CanViT-B's canvas from t glimpses on the recipient grid (14 x 14) through S1's `CanViTEncoder` (same preprocessing, model and readout), and returns a `TokenGrid` `[B, 14, 14, D]`. `run(frames, ts)` reads the canvas after each t in one pass (canvases at t = 1, 2, 4, 8, 16 are prefixes of one rollout).
  - Glimpse orders (`orders.py`): `c2f`, `eg_c2f`, `random` (CanViT's R-IID pretraining distribution), plus `full_then_random` (F-IID). Rebuilt from canvit-pytorch's policies so every draw comes from a seeded `torch.Generator`; C2F tiles use canvit-pytorch's Z-order. After the last quadtree level (`max_level`, default 2, so 21 glimpses) C2F and EG-C2F wrap to the full scene.
  - EG-C2F on 14 x 14: canvit-pytorch only allows power-of-two canvas grids for it. Here each canvas cell is weighted by the fraction of its area inside a tile, which equals canvit's 0/1 masks on power-of-two grids (tested). The entropy comes from the released ADE20K probe for CanViT-B in21k (`released_probe_repo()`, trained on a 32 x 32 canvas of 512 px scenes); it is a 1 x 1 convolution, so it runs on 14 x 14 cells, but it only steers where EG-C2F looks.
  - Glimpse count convention: t is the number of glimpses taken. E1's CanViT donor ("t = 0" in the handoff) is t = 1 here: one full-scene glimpse, which is C2F's and EG-C2F's first glimpse. Tested equal to S1's encoder output bit for bit, so maps fitted on the S1 CanViT cache apply. t = 0 is the learned init canvas, the same for every frame.
  - Pixels seen (`coverage.py`), per frame, in the frame's own pixels: `coverage` is the fraction inside any glimpse box (1.0 from t = 1 for C2F); `pixels_seen` weights each pixel by its best sampling density `min(1, (glimpse_px / crop_px)^2)`, so it reaches 1.0 only when every pixel was seen at native resolution. H4 ("under 50% of the pixels") should use `pixels_seen`. On a 224 px PushT frame with 128 px glimpses: 0.33 after the full-scene glimpse, 1.0 after the 4 quadrants (t = 5).
  - `build_canvas_encoder(order, n_glimpses, seed, device, incremental)` is the `Encoder` S5 asked for: `model_id` is `canvit_vitb16` (S1's id, for the map lookup) and `name` carries order, t, mode and seed. Fresh mode starts a new canvas each call (re-seeded, so deterministic); incremental mode keeps the canvas and adds `n_glimpses` glimpses of the given frames per call, `reset()` between episodes, batch size fixed between resets. `pixels_seen` and `coverage` are set after each call; in incremental mode they restart when the frames change. `glimpse_log` keeps every glimpse box for S6's GIFs.
  - Tests (`tests/active/`, tiny random-init CanViT and probe, CPU): 37 new; full suite 146 passed, 13 skipped (real-weight tests) in about 20 s.
- Not run yet (needs Hugging Face, which this container cannot reach): `PKW_WEIGHTS=1 uv run --no-sync pytest -q -s tests/active/test_weights_active.py`. Real CanViT-B and the released probe: t = 1 equals S1 within 1e-5 for C2F and EG-C2F, and 16 glimpses for each order, with timing and pixels seen printed. About 5 minutes on one GPU, also fine on a CPU node. If the probe repo name is wrong, pass `probe_repo=` (the name follows `canvit_pytorch.hub.repos`).
- For S5: closed-loop E2 needs one canvas per env. DINO-WM's MPC encodes the observation history and the goal in shared batches, so incremental mode should be fed only the newest observation of each env, in a fixed env order, with the goal encoded by a separate fresh-mode encoder. The canvas at t > 1 drifts from the t = 1 distribution the map was fitted on; consider also fitting per-(order, t) maps on fit-split canvases (`GlimpseCanvas.run` gives all t in one pass; 5,000 frames x 14 configs x 0.39 MB is about 28 GB fp16, so 1,000 frames is about 5.6 GB).
- Blocked: nothing.
- GPU hours: 0. E2 estimate (S5, week 5), PushT, 50 episodes per config, from S3's timings: 14 distinct configs (3 orders x t in 1, 2, 4, 8, 16; C2F and EG-C2F share t = 1). Open-loop CEM 14 x 50 x 196 s = 38 GPU hours; closed-loop MPC 14 x 50 x 357 s = 69 GPU hours; about 107 in total, about 27 hours of wall time at the 4-job QoS limit. Canvas encoding is small next to CEM.

## S5 Runs

- Done (1 Dec 2026, CPU only, 0 GPU hours), `src/pkw/run/`, `configs/exp/`, `scripts/`:
  - `maps.py`: fit on the fit split, pick hyperparameters on val (ridge alpha, PCA k by val relative residual; learned maps log val residual per epoch), save to `results/maps/{env}/{donor}_L{layer}_{map}.pt` with the val geometry of the pair (retrieval top-1 with gallery size, mKNN k = 10, linear CKA, val residual) for the RQ2 scatter. Floors: `random_orthogonal`, `shuffled_procrustes` with whole frames shuffled.
  - `e1_rollout.py`: open-loop rollouts on DINO-WM's own held-out trajectories, `num_hist` history frames, horizon up to 10 world-model steps, native vs swapped start; cosine and MSE to the native encoding of the true future frame per horizon, paired MSE ratio per horizon with intervals (H3), start error, and the action-ranking metric over 16 candidate action sequences per window (true sequence plus noisy ones), swapped vs native goal cost.
  - `e1_plan.py`: DINO-WM planning with `SwappedEncoder`, E0's plan configs and seeds (99 to 108), open-loop CEM by default, MPC capped at 5 rounds as an option.
  - `e2_glimpse.py`: plans from S4's `build_canvas_encoder(order, t)` through the E1 CanViT map, logs mean `pixels_seen` and `coverage`. Fresh canvas per encoded image only (see Next).
  - `prep.py` and `data.py`: missing caches (fit and val) and map fits per env. Wall and PointMaze frames come through DINO-WM's own loader (`scripts/cache_features.py --source dinowm`), so DINO-WM's held-out 10% (random split, seed 42) never enters fit or val. PushT keeps the mp4 source of the existing cache.
  - `sweep.py`: expands `configs/exp/{exp}.yaml` phases, skips configs already run on test, prints jobs and a GPU-hour estimate from the E0 timings, writes a Slurm array (`scripts/cluster/sweep.sh`, prep array first, job array `afterok` on it), and submits only after a yes on a terminal or `--yes`.
  - `summary.py`: `python -m pkw.run.summary {e1_plan,e1_rollout,e2_glimpse}` writes `results/{exp}/summary.csv` and `.json` (pooled success with 95% bootstrap intervals over episodes, retention vs E0 native, paired over seeds; RQ2 Spearman of each geometry score vs retention) and a quick-look PNG.
  - Guard for rule 4: every runner refuses to rerun a config whose key already has results, unless `--force`.
  - Tests (`tests/run/`, tiny real `VWorldModel` from the submodule, synthetic caches with known maps): 29 pass. Full suite 141 passed, 6 skipped.
- Estimates (P100 hours, from E0 times; printed by `python -m pkw.run.sweep <exp> --phase <p>`): e1_plan smoke 0.5; e1_plan week3 + week3_floors 35 (840 episodes, about 9 h of wall time at 4 parallel jobs); e1_rollout week3 2.0; e2_glimpse pilot 6.5. Not submitted: Antoine approves every cluster submission.
- Smoke on the cluster (1 Dec 2026, Antoine's go, 0.8 GPU h, P100): prep, `e1_plan` and `e1_rollout` smoke all ran end to end on the real checkpoint (docs/EXPERIMENTS.md). Measured: a dinov3 swap plans at 276 s per PushT CEM episode vs 196 s native, and a rollout map takes about 7 to 10 min; `sweep.py` constants updated. Revised estimates: e1_plan week3 33 GPU h, week3_floors 14, e1_rollout week3 4 (about 51 GPU h, 13 h of wall time at 4 parallel jobs).
- Week-3 block, first try (1 Dec 2026, jobs 1130102 to 1130106): the Wall prep died with SIGBUS. Cause: `cache_features.py` used one temp memmap file per (encoder, layer, split) in a shared `cache/.tmp`, so the PointMaze and Wall preps, started together, wrote the same file and one removed it under the other. Fixed: one private temp folder per call, regression test `test_concurrent_envs_do_not_share_temp_files`. Caches written by that prep (PointMaze, PushT val SigLIP 2) and maps fitted from them are moved aside and rebuilt.
- Week-3 block done (1 Dec 2026, jobs 1130114, 1130115, 1130118, all completed, 44.9 GPU h: prep 0.61, plan 41.72, rollout 2.54; summaries in CPU job 1131512). Rows in docs/EXPERIMENTS.md. Reading:
  - H1 not met by rotation. Ridge is partial: dinov3 ridge retention 0.90 on Wall (0.54 vs 0.60, 50 episodes) and 0.44 on PushT (0.38 vs 0.86, 50 episodes). PointMaze is uninformative (shuffled floor 0.90 with dinov3, 20 episodes).
  - RQ2: retrieval top-1 and val residual track planning success (|Spearman| 0.75 to 1.00, 8 configs per task); CKA and mKNN do not.
  - H3: the swapped / native MSE ratio falls with horizon on PushT and Wall, so swap error does not compound; the loss sits at the encoder interface.
- GPU hours so far: smoke 0.8, week-3 44.9, e1_probe 0.05 (job 1131718, crashed on a 317 GB one-hot, fixed) + 0.49 (job 1132145). Total 46.2.
- e1_probe (2,000 ADE20K val images): DINOv3 rotation keeps 0.95 [0.93, 0.97] of native mIoU and ridge 0.77; SigLIP 2 rotation 0.56, ridge 0.37; floors 0.01 to 0.02. Rotation wins on segmentation while ridge wins on planning, consistent with (not proof of) geometry transferring through a rotation while planning needs more. For S6: maps are refit on ADE20K, so the comparison is per map type, not per fitted map.
- Blocked: nothing in code. Cluster runs wait for Antoine's go.
- Next:
  1. Done: week-3 phases.
  2. Done: `e1_probe` (job 1132145).
  3. Note for S6 (report): Antoine wants the report to state the difference between function (world model, planning: dynamics, compounding error, action ranking) and geometry (retrieval, mKNN, CKA, segmentation); see DECISIONS 2026-12-01. Put e1_probe retention next to e1_plan retention for the same maps.
  4. E2 closed-loop variant (canvas kept across MPC rounds): S4's incremental encoder keeps one canvas per batch row, while DINO-WM's MPC encodes history, goals and the 300 CEM copies in batches of different sizes. Needs a hook in the MPC loop that feeds only each env's newest observation; goals use a fresh encoder.
  5. S4 merged (PR #5). Before any E2 job, in the same approved block: the S4 real-weight check `PKW_WEIGHTS=1 uv run --no-sync pytest -q -s tests/active/test_weights_active.py` (about 5 GPU min, downloads CanViT-B and the ADE20K canvas probe; confirms the probe repo name eg_c2f loads, else pass `probe_repo=` to `build_canvas_encoder`). Then the `e2_glimpse` pilot.
- Block of 2 to 7 Dec 2026 done (Antoine's typed go for each part; rows in docs/EXPERIMENTS.md): more_donors 19.5 GPU h, e1_state_probe 0.23, E2 pilots 6.3 + 6.0, rollouts all_maps 8.2, map_ablation 40.4, mpc_best 8.9, E2 orders 50.2. On 7 Dec: e1_state_probe `--mapped-own` 0.7 and rollouts at layers 6, 8, 10 for 2.3. All jobs completed. S5 total about 190 GPU h.
- Reading:
  - H1 is met only by a nonlinear map on PushT: dinov3 mlp 0.80 [0.68, 0.90] vs native 0.86 (50 episodes). Ridge gets 0.38 and rotation 0.04. With MPC, dinov3 ridge reaches 0.52 on PushT (native 0.88) and 0.96 on Wall (equal to native).
  - The pose probe shows that the maps keep PushT's pose information: a readout retrained on the mapped tokens gets 55% to 64% for dinov3 (native 60.5%), including the random rotation, which plans at 0%. Planning fails because the features land in the wrong place for the frozen world model, not because the information is lost.
  - Middle layers help SigLIP 2 ridge rollouts (step-1 MSE ratio 3.9 at layer 6 vs 7.3 at the final layer) but barely change dinov3. There is no middle-layer planning run.
  - E2: per-(order, t) maps are required (a t = 1 map gives 0/20 at t >= 4). eg_c2f is best at every t > 1 (PushT 33/50 at t = 8, native 43/50). random catches up with t.
- Result files for S6: /mnt/project-files/reports/s5-results/ (README.md). Full summaries are on Antoine's PC in C:\tmp\pkw_results_20261207.
- Cluster: idle. Home is at 83.5 GB of about 100 (the Wall and PointMaze final-layer caches and the middle-layer caches were deleted with Antoine's go and can be rebuilt by prep).
- Not run (each needs a go): middle-layer planning for siglip2 ridge (3 to 5 GPU h plus a 0.5 h re-cache); a second rollout seed (2 to 4 GPU h); E2 closed loop (not coded, about 69 GPU h); E3; the review controls in paper section 4.7; the seeds 103 to 108 split.
- Blocked: nothing.

- 15 Dec 2026, open TODOs of the report (reports/paper/README.md), code only, 0 GPU hours (branch `claude/project-thread-578sez`):
  - Review controls (paper 4.7): (a) noise calibration maps `noise_{iso,cov}+{donor}+{map}` on native tokens at a reference map's val residual (`pkw.run.controls`); (b) DINOv2-B/14 donor `dinov2_b`; (c) DINO-WM trained on a donor's own tokens (`pkw.run.donor_wm`, `scripts/train_dinowm.py`, planned with `--map own_wm`); (d) linear map trained through the frozen predictor (`pkw.run.wm_map`, map `wm_linear`, trained by prep from the ridge map); (e) low-res native view `dinov2_lr128` with the identity map, and a shuffled per-t E2 floor; (f) V-JEPA 2 and CanViT floors; (g) rollouts against mapped targets and ranking under the full and proprio-only cost (`e1_rollout --metrics v2`); (h) PushT agent / block mask readout with the E1 maps (`pkw.run.e1_mask_probe`); (i) maps fitted on ADE20K at the planning grid (`pkw.run.xdomain`, map names `{map}@ade20k`).
  - E2 closed loop (`pkw.run.e2_closed`, `e2_glimpse --mode incremental --planner mpc_cem`): one canvas per env kept across MPC rounds through a hook on DINO-WM's `MPCPlanner.plan`; goal on a fresh canvas. Map choice (per-t vs fitted on accumulated canvases, donor `canvit_acc_{order}_g{g}`) on the planning-val seeds 200 to 203 (phase `closed_val`); phase `closed` refuses to run until `map_fit` is set from it.
  - E3 (`pkw.run.e3_intphys`): V-JEPA 2 encoder + predictor as recipient, IntPhys dev split by matched set into val and test halves; context length, aggregation and tubelet pairing chosen on val; maps fitted on val-half frames.
  - SigLIP 2 ridge planning at layer 6 (phase `layers_siglip2`).
  - Plumbing: `build_donor` for every donor name; prep caches only for maps not fitted yet and removes the donor caches it wrote once their maps are fitted (`--keep-caches` to keep); sweep phases may set their own `group_by`; planning-val seeds in `PLANNING_VAL_SEEDS`.
  - Cluster scripts: `scripts/cluster/{e1_mask_probe,xdomain,e3_intphys,donor_wm}.sh`. New sweep phases: e1_plan `layers_siglip2`, `floors_more_donors`, `noise_pusht`, `noise_wall`, `positive_control`, `lowres_native`, `cross_domain`, `wm_trained_map`; e1_rollout `mapped_targets`; e2_glimpse `floor`, `closed_val`, `closed`.
  - Tests: 225 passed, 11 skipped (CPU).
  - Not run: every job waits for Antoine's typed go.

## S6 Report

- Done (3 Dec 2026, no GPU): `reports/paper/`, LaTeX skeleton of the arXiv note with every section in place. Written: Introduction (RQ1 to RQ4, function vs geometry framing, positioning against arXiv 2608.23720 and 2609.05461), Method (recipient, function vs geometry, donors, maps, CanViT canvas) and Experimental protocol (splits, E0, E1, readout tests, E2, statistics, hypotheses, deviations). References in `refs.bib`; 2026 entries checked on arXiv. Two TikZ method figures. Results, Discussion, Conclusion, Related work and Abstract are stubs; results figures are placeholders that name the summary file on the cluster. `make` in `reports/paper` builds a 16-page PDF with no warnings.
- Corrections found while drafting: arXiv 2609.05461's title is "Do Latent World Models Really Select the Right Actions?"; the name ARC-Bench does not appear in its PDF (docs/LITERATURE.md should drop it). arXiv 2611.35007 (Content-Geometry Tradeoff) exists and is now cited.
- Round 2 (3 Dec 2026): adversarial review on PR #8 addressed in text only (Antoine: no cluster time now). Disclosed every choice made on evaluation seeds 99 to 108 (E2 pilot reuse, ridge for E2, MPC pair, PointMaze dropped), added a planning-val block for future decisions, 2x2 test taxonomy, mapped-goal bias argument, Clopper-Pearson intervals, H2 exploratory, H4 only testable at t <= 2, thresholds timestamped at e2f27de, E3 protocol after Garrido et al. 2502.11831, and a list of nine controls (04.7) left open for later cluster time.
- Round 3, methods pass (4 Dec 2026, Antoine: methods and choices now, results after the block): new section 4.10 "Run history and design choices" (dated table of every choice made during the S5 runs, with reason and the data it used; hardware P100 vs 3090; storage quota; checks before E2; three bugs that changed no number), E2 protocol rewritten around the two pilots and the random t=1 map, deviations completed (rotation to ridge for E2, added readouts, upper bound not run). Results sections stay placeholders.
- Round 4, results pass (7 Dec 2026, from the S5 summaries copied to `reports/paper/data/s5/`): Results for E0, E1, rollouts and ranking, RQ2 with the segmentation and pose readouts, E2 open loop, with verdicts on H1 to H4 (H1 fails for rotation, holds at point estimate only for the DINOv3 MLP; H2 fails for in-domain retrieval and residual; H3 not supported, ratios fall; H4 not met). Five pgfplots figures and the E1 table generated from `data/s5/` by `scripts/make_figure_data.py`. Related work, Discussion, Limitations, Conclusion and Abstract written. Compute filled (about 186 GPU h for the S5 blocks). PDF 31 pages.
- 7 Dec 2026, later: added the retrained (`--mapped-own`) PushT pose readout (maps move the pose, not destroy it; the random rotation keeps it and plans 0/20) and middle-layer PushT rollouts (SigLIP 2 ridge better at layer 6) to Results, Discussion and Compute.
- Results TODOs left: paired differences with intervals and the C2F seeds 103 to 108 split (need per-episode logs on the cluster), ranking intervals (full rollout summary), mapped-target ratio, planning at middle layers, E2 closed loop, E3, film strip.
- Open `\todo`s: whether H1 to H5 thresholds were frozen before the first E1 results (Antoine to check), the E2 closed-loop map choice, the E3 fit data and temporal pairing, the middle-layer sweep, total GPU hours. E2 closed loop and E3 are in the report (Antoine, 3 Dec 2026).
- Next: review of the results pass, the open controls when cluster time is allocated, then blog post 1.
- GPU hours: 0.

## Change requests for `src/pkw/types.py`

None yet.

## Other change requests

- (S1, 30 Nov 2026) Python 3.11 to 3.12 for `canvit-pytorch`. Approved by Antoine and done in PR #3.

## Audit fixes (17 Dec 2026)

- Source: an external adversarial audit of main at 859ef5d (21 findings, no sabotage found). Every finding was checked against the code; all reproduce. Branch `claude/project-thread-iptyxs`, stacked on PR #9.
- Fixed in code, each with a test that fails before the fix:
  - BUG-01 (critical): V-JEPA 2 ran at 224 px with the 256 px checkpoint's RoPE row length of 16, so 182 of 196 tokens had wrong (row, column) positions. `VJEPA2Encoder` now sets every RoPE attention layer's grid to the input grid. Cache id is now `vjepa2_vitl16_r14`; `get_map` refits any V-JEPA 2 map without that id. Every S5 V-JEPA 2 number (planning, floors, rollouts, geometry) is invalid. E3 is not affected (it runs V-JEPA 2 at 256 px).
  - BUG-02: E2 fresh canvases re-seeded one generator per call, so with the CEM start frame deduplicated to batch 1, every episode's start saw the same random and C2F viewpoints, and draws depended on batch size and slot. `GlimpseCanvas(viewpoints="per_frame")` (default) seeds each scene from its pixels and the glimpse seed. Random and C2F (t >= 2, and random t = 1) canvas donors are now `canvit_{order}_t{n}_pf` and their E2 jobs carry `viewpoints: per_frame`, so S5 caches, maps and runs are never reused for them. EG-C2F and C2F t = 1 are unchanged. `PixelsRecorder` now weights calls by batch size.
  - BUG-05 (ties in action ranking pick candidate 0), BUG-06 (NaN ranked first), BUG-07 (paired retention point over the shared seeds), BUG-10 (CUDA device and RNG, chunked val, ridge NaN alpha), BUG-11 (seed collisions raise; E0 keeps the run with most episodes), BUG-12 (git_sha backfill; rollout summary exports `swap_vs_native` and the ratio of means `mse_ratio_of_means`), RSN-01 (Procrustes docstring and tests: thin SVD is not Stiefel-optimal when d_s > d_t), RSN-02 (`geometry_vs_function` drops floors by default), BUG-08 (CI checks out the submodule; two tests that need hydra now skip without it).
- Paper and docs: BUG-03 (pooled RQ2 used success, now retention: real maps retrieval rho 0.48 [0.15, 0.73]), BUG-09, RSN-03 to RSN-08 text fixes, V-JEPA 2 caveat, E2 fresh-seed C2F curve (seeds 103 to 108: 16/30, 15/30, 15/30).
- Not fixed: BUG-04 (identical Wall/PushT random t = 2 geo_val_residual) needs the PC or cluster copy of the raw metrics; the E2 rerun regenerates that row anyway. BUG-13 minor guards (DedupEncoder with num_hist > 1, mknn on constant input, get_map seed in the file name) left for later. No Stiefel-optimal rotation map was added.
- Reruns needed (each needs Antoine's go): see the PR. CPU only: rebuild the e1_plan, e1_rollout and e2 summaries with this code.
- Tests: 239 passed, 15 skipped (CPU, with the submodule checked out). GPU hours: 0.
