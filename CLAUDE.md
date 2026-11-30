# Platos_Key (package `pkw`)

Question: does a closed-form rotation + scale make world embeddings interchangeable across vision models, so a world model trained on one encoder can predict and plan with another? Full spec: docs/HANDOFF.md.

## Setup
- Python 3.11 with uv: `uv sync --extra cpu` (or `--extra cu124` on a CUDA GPU), then `uv run pytest -q`.
- DINO-WM goes in third_party/dino_wm (git submodule, pinned commit). S3 adds it; see docs/STATUS.md.

## Rules
1. At session start, read docs/HANDOFF.md and docs/STATUS.md.
2. Edit only the directories your session owns (HANDOFF, Claude Code sessions table).
3. Never edit src/pkw/types.py. Write change requests in docs/STATUS.md.
4. Fit maps on the fit split only. Choose layers and hyperparameters on val. Run test once per config.
5. Every run writes results/{exp}/{run_id}/ with config.yaml, metrics.json, git SHA and seed, and gets a line in docs/EXPERIMENTS.md.
6. Ask before any job over 1 hour or any download over 20 GB.
7. Math code is test-first: every map has a synthetic test with a known answer.
8. End of session: update your block in docs/STATUS.md (done, blocked, next), push, open a PR with test output.
9. Docs and posts: plain and specific, no em dashes, every number with its episode count and interval.

## Glossary
- donor: encoder whose features we map. recipient: the space the world model consumes (DINOv2 for DINO-WM).
- native: the recipient encoder in its own world model (ceiling).
- retention: swapped metric divided by native metric.
- glimpse order: C2F, EG-C2F or random (CanViT).
