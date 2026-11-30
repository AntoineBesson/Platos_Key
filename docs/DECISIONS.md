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

The Hazy scale is ||Y~||_F / ||X~||_F. When d_s > d_t (ViT-B donors into a smaller DINOv2), R keeps only d_t directions of X, so that ratio shrinks the map by about sqrt(d_t / d_s); on a synthetic known answer it misses the true scale by exactly that factor. Our default is ||Y~||_F / ||X~ R||_F, which is identical to the Hazy ratio whenever d_s <= d_t and recovers the true scale in both cases. Every fit also logs the Hazy and least-squares scales in `diag`, and `ProcrustesScale(scale="hazy")` reproduces the post exactly.

A related caveat: when d_s > d_t, noise-free Y = s X R + b is recovered exactly only if X's covariance leaves range(R) invariant (true for whitened X). With anisotropic X the rotation is the best semi-orthogonal fit, not the generator; ridge recovers any affine generator.

### 2026-11-30: Action-ranking metric for E1 (S2)

arXiv 2609.05461 shows closed-loop success can hide a latent that ranks actions badly. `pkw.metrics.action_ranking` compares how the swapped and the native latent rank the same K candidate action sequences per episode (Spearman, Kendall, top-1 agreement with chance 1 / K, normalised regret). It also accepts a simulator cost as reference. S5 decides where it enters E1.

### 2026-11-30: Ridge alpha is per sample (S2)

Ridge solves (X~^T X~ + alpha n I) W = X~^T Y~, so one alpha grid works for any fit-split size. The intercept is not penalised.

