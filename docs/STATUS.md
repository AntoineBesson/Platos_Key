# Status

One block per session. Each session updates its own block at the end of every run: done, blocked, next, GPU hours.

## S0 Bootstrap

- Done (30 Nov 2026): scaffold, `pyproject.toml` (uv, Python 3.11, cpu and cu124 extras), `src/pkw/types.py`, CLAUDE.md, docs files, CI (ruff + pytest on CPU), contract tests.
- Blocked: nothing.
- Not done, handed to S3: `third_party/dino_wm` submodule. Add it with
  `git submodule add https://github.com/gaoyuezhou/dino_wm third_party/dino_wm`, then check out and record the commit you reproduce with.
- GPU hours: 0.

## S1 Encoders

- Not started. Starts after S0 merges.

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

- Not started. Starts after S0 merges. First task: add the DINO-WM submodule (see S0), then E0 on PushT.

## S4 Active vision

- Not started. Starts after S1 merges.

## S5 Runs

- Not started. Starts after S1, S2 and S3 merge.

## S6 Report

- Not started. Starts after first E1 results.

## Change requests for `src/pkw/types.py`

None yet.
