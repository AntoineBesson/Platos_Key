# Decisions

Dated decisions and why. Newest at the bottom.

## Open (owner: Antoine)

- Repo public from day 1 or from week 3. Note: the GitHub repo is currently public.
- GPU provider and monthly cap.
- Blog platform and X account strategy.
- E3 in or out (decide in week 6).
- Share early results with the Hazy authors before or after post 1.
- Freeze H1 to H5 thresholds after E0 (end of week 1).

## Log

### 2026-11-30: Package name and layout

The GitHub repo is `Platos_Key`; the Python package is `pkw` as in the handoff. Layout follows the handoff exactly.

### 2026-11-30: Torch install split into cpu and cu124 extras

CI installs CPU torch to stay small and fast; the RTX 2060 and rented GPUs use `--extra cu124`. Both extras resolve the same torch version range.

### 2026-11-30: DINO-WM submodule deferred to S3

S0 could not pin a DINO-WM commit from its environment, so S3 adds the submodule at the commit it reproduces with.

### 2026-11-30: Procrustes scale when the donor is wider than the recipient (S2)

The Hazy scale is ||Y~||_F / ||X~||_F. When d_s > d_t (ViT-B donors into a smaller DINOv2), R keeps only d_t directions of X, so that ratio shrinks the map, by up to sqrt(d_t / d_s). The full factor is reached for isotropic donors (a synthetic known answer misses by exactly that). Real ViT features are anisotropic and the gap shrinks: in Antoine's 768 to 384 simulation (n = 20k, 30% noise, power-law donor spectrum with decay a), Hazy / projected was 0.72, 0.80, 0.94 and 0.99 for a = 0, 0.5, 1.0 and 1.5. E1 tables should report the logged `scale_hazy / scale_projected` per donor. Our default is ||Y~||_F / ||X~ R||_F, which is identical to the Hazy ratio whenever d_s <= d_t and recovers the true scale in both cases. Every fit also logs the Hazy and least-squares scales in `diag`, and `ProcrustesScale(scale="hazy")` reproduces the post exactly. The norm-matched scale is not MSE-optimal under noise (lstsq / projected was 0.87 to 0.94 in the same simulation), so say so next to any relative residual. Needs Antoine's sign-off, since the handoff says the scale follows the Hazy post.

`RandomOrthogonal` applies the same scale rule to its own random R, so both floors (random and shuffled) are norm-matched to ||Y~|| and differ from the real fit only in direction. The Procrustes fit's scale is kept in `diag["scale_procrustes_fit"]`.

A related caveat: when d_s > d_t, noise-free Y = s X R + b is recovered exactly only if X's covariance leaves range(R) invariant (true for whitened X). With anisotropic X the thin-SVD rotation is neither the generator nor the best semi-orthogonal fit: when d_s > d_t, ||X~ R||_F depends on R, the least-squares semi-orthogonal (Stiefel) problem has no closed form, and U V^T can be far from its optimum (audit 17 Dec 2026: residual 0.74 where an exact semi-orthogonal map gives 0). `ProcrustesScale` is the standard closed-form Procrustes map Plato's Key uses, not the optimal semi-orthogonal map. Ridge recovers any affine generator.

### 2026-11-30: Action-ranking metric for E1 (S2)

arXiv 2609.05461 shows closed-loop success can hide a latent that ranks actions badly. `pkw.metrics.action_ranking` compares how the swapped and the native latent rank the same K candidate action sequences per episode (Spearman, Kendall, top-1 agreement with chance 1 / K, normalised regret). It also accepts a simulator cost as reference. S5 decides where it enters E1.

### 2026-11-30: Ridge alpha is per sample (S2)

Ridge solves (X~^T X~ + alpha n I) W = X~^T Y~, so one alpha grid works for any fit-split size. The intercept is not penalised.

### 2026-11-30: Python 3.12 and the cu126 extra (S1)

Antoine chose to move from Python 3.11 to 3.12 so `canvit-pytorch` (Python >= 3.12, torch >= 2.9) installs in the main environment for the CanViT donor (E1) and canvas builder (E2). PyTorch publishes no cu124 wheels after 2.6, so the GPU extra is now `cu126` (`uv sync --extra cu126`), which still supports the RTX 2060 (sm_75).

### 2026-11-30: DINO-WM pinned at 0a9492f and run from the pkw environment (S3)

`third_party/dino_wm` is pinned at `0a9492f` ("add checkpoints"), the head of DINO-WM `main` and the commit that ships the plan configs for the released checkpoints. DINO-WM's own environment is Python 3.9 with torch 2.3; we run its code unmodified in the pkw environment (Python 3.12, torch 2.14 cu126) through `pkw.wm.dinowm`, so E0 and E1 share one interpreter and the swap hook can call any pkw encoder. Shims, none inside the submodule: a `d4rl` stub when d4rl is absent (PushT and Wall never use it; PointMaze needs the real mujoco-py), `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` for the pickled checkpoints, and wandb off (`plan.py`'s `main` forces it on, so we call `planning_main` ourselves with the same Hydra config). The planning deps are the `wm` extra (`uv sync --extra cu126 --extra wm`); pymunk is pinned at 6.8.0 like DINO-WM because PushT physics depends on it. numpy is 2.x (canvit needs it); gym 0.23.1 warns about it but PushT and Wall run.

### 2026-11-30: Where the encoder swap happens (S3)

`VWorldModel.encode_obs` resizes the 224 px planner frame to 196 px and calls `wm.encoder`. The swap replaces both: the resize becomes the identity and `wm.encoder` becomes `SwappedEncoder(donor, map)`, which turns the normalized frame back into uint8 RGB (exact), lets the donor do its own preprocessing, applies the map and returns `[B, 196, 384]`. Proprio and action embeddings, the predictor, CEM, MPC and the env stay DINO-WM's. Every frame the planner encodes (start, goal, each MPC re-observation) goes through the donor, so goals are donor-encoded too.

### 2026-12-01: E0 protocol on the school cluster (S3)

Antoine's choices (30 Nov): run on the cluster, closed-loop PushT on the 3090 partition, 10 to 20 GPU hours approved. DINO-WM's MPC has no round limit (`max_iter: null`), so one unsolvable episode keeps a job running forever; we cap MPC at 5 rounds (25 planned steps, 125 env steps) and count unsolved episodes as failures. Every uncapped Wall and PointMaze run ended within 2 rounds, so the cap only changes PushT, where the paper's setting is unknown. 50 episodes are run as 10 seeds of 5 episodes (99 to 108) so each job stays under an hour; episodes differ from a single seed-99 run of 50 but are drawn the same way. Two compute shims leave the function unchanged: predictor attention in batch chunks (P100 memory) and the repeated CEM start frame encoded once.

### 2026-12-01: E1 run protocol (S5)

- Planner: E1 planning defaults to open-loop CEM (`plan.yaml planner=cem`, E0's open-loop rows as native). Its cost per episode is fixed (76 to 196 s on a P100), while MPC runs until success or 5 rounds, so a failing swap costs up to 5 times more per episode, and replanning can hide a latent that ranks actions badly (docs/LITERATURE.md). MPC is a phase (`mpc_best`) for the best donor and map once the CEM table is in.
- Seeds: E1 and E2 use E0's seeds 99 to 108 (5 episodes each), so start and goal states match the native runs and retention intervals are paired over seeds.
- Floors (random orthogonal, shuffled Procrustes) get 20 episodes (seeds 99 to 102) instead of 50: they only need to show they sit near zero.
- Map checkpoints are per env: `results/maps/{env}/{donor}_L{layer}_{map}.pt` (the handoff's path has no env, but maps are fitted on one env's frames).
- Wall and PointMaze: DINO-WM splits one dataset folder 90/10 (seed 42) into train and held-out. Our fit and val splits come only from its train part (`cache_features.py --source dinowm`), and E1 rollouts use its held-out part, so maps are fitted only on frames of the world model's training trajectories and the held-out trajectories stay for test.
- E1 rollouts: one window per held-out trajectory, start time drawn with the seed, `num_hist` history frames from the data, horizon up to 10 world-model steps (clipped to the trajectory length), 16 candidate action sequences for action ranking (the true one plus 15 with Gaussian noise of scale 0.1 to 2.0 in normalized action units on the actions that shape the future). Goal cost is the visual-token MSE of the last prediction to the goal latent, each side with its own encoder.

### 2026-12-01: Function vs geometry framing, and a segmentation stitching test (Antoine, S5)

Antoine asked that the report make explicit the difference between what the world model needs and what other uses of these encoders need. Retrieval, mKNN, CKA and segmentation read "what is where" in one image (geometry and semantics). Planning with DINO-WM needs the mapped features to carry the scene's dynamics: the predictor rolls them forward under actions, its errors compound over steps, and CEM must rank many imagined futures correctly. A map can preserve geometry and still break planning (first PushT numbers: DINOv3 ridge retrieves the right frame among 1,000 about 70% of the time on val, yet keeps 0.38 / 0.86 of native planning success over 50 episodes).

To measure the geometric side on a standard task, `pkw.run.e1_probe` adds a stitching test: a linear segmentation probe (150 ADE20K classes) trained on DINOv2 patch tokens, read on mapped DINOv3 and SigLIP 2 tokens, with retention = mapped mIoU / native mIoU, the same floors, and a probe trained on each donor's own tokens as upper bound. Maps for this test are fitted on ADE20K training images (fit and val splits), test is the ADE20K validation set, run once. Runs after the week-3 E1 block, with Antoine's go (about 1 GPU hour plus a 0.9 GB download).
