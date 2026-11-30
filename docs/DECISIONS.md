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

### 2026-11-30: Python 3.12 and the cu126 extra (S1)

Antoine chose to move from Python 3.11 to 3.12 so `canvit-pytorch` (Python >= 3.12, torch >= 2.9) installs in the main environment for the CanViT donor (E1) and canvas builder (E2). PyTorch publishes no cu124 wheels after 2.6, so the GPU extra is now `cu126` (`uv sync --extra cu126`), which still supports the RTX 2060 (sm_75).
