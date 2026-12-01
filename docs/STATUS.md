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
- E0 reproduced (docs/EXPERIMENTS.md, 50 episodes each, 95% intervals): PushT open-loop CEM 0.86 [0.76, 0.94] (paper 0.86), PushT MPC 0.93 [0.82, 1.00] on 40 of 50 episodes so far (paper 0.90; last 10 rerunning), Wall MPC 0.96 (0.96), Wall CEM 0.60 [0.46, 0.74] (0.74), PointMaze MPC 1.00 (0.98), PointMaze CEM 0.98 (0.80). All within 10 points except Wall open-loop (14 under, interval reaches the paper), so the E0 kill rule does not fire. Time per episode: PushT 196 s (CEM, P100) and 281 s (MPC, RTX 3090); Wall 66 to 76 s; PointMaze about 110 s (P100).
- Done for S1 on the cluster: `PKW_WEIGHTS=1 pytest tests/encoders/test_weights.py` 6 passed (DINOv2 matches DINO-WM within 1e-3; DINOv3, SigLIP 2, V-JEPA 2, CanViT dims and grid). PushT fit-split cache for all five encoders, final layer, 5,000 frames (`~/pkw/cache` on the cluster, 7.5 GB).
- PointMaze: mujoco-py 2.1 is built in user space on the cluster (`scripts/cluster/setup_mujoco.sh`, `--extra maze`); rerun it after any env sync.
- Note for S1: CanViT fails with `--dtype fp16` (`vpe` frequencies stay fp32); the cache was built with `--dtype fp32` compute and fp16 storage.
- Note for S2: on GPU, `tests/test_align.py::test_learned_linear_converges_to_known_map` fails with a cuda/cpu device mismatch at `src/pkw/metrics/geometry.py:87`; it passes on CPU.
- Next (S5, E1): `SwappedEncoder(build_encoder(donor), latent_map)` passed as `encoder=` to `pkw.wm.dinowm.run_plan` (or `DinoWM.plan`) plans with a donor; `DinoWM.rollout` gives open-loop latents from a mapped start.
- GPU hours: about 11 (E0 10.9 on P100 and RTX 3090, caches 0.2, tests and failed tries the rest).

## S4 Active vision

- Not started. Starts after S1 merges.

## S5 Runs

- Not started. Starts after S1, S2 and S3 merge.

## S6 Report

- Not started. Starts after first E1 results.

## Change requests for `src/pkw/types.py`

None yet.

## Other change requests

- (S1, 30 Nov 2026) Python 3.11 to 3.12 for `canvit-pytorch`. Approved by Antoine and done in PR #3.
