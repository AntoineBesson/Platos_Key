# Plato's Key for world models

Can a closed-form rotation plus scale move one vision model's scene representation into another
model's world model, so that the world model still predicts and plans correctly? We test this on
DINO-WM (trained on DINOv2 features) with donor encoders DINOv3, SigLIP 2, V-JEPA 2 and CanViT, and
extend it to active vision: can a canvas built from a few CanViT glimpses stand in for a full view?

Status: week 1 setup. The research plan is in [docs/HANDOFF.md](docs/HANDOFF.md); progress is in
[docs/STATUS.md](docs/STATUS.md).

## Setup

```bash
uv sync --extra cpu      # or: uv sync --extra cu124 on a CUDA machine
uv run pytest -q
uv run ruff check .
```

## Layout

| Path | What | Owner |
| --- | --- | --- |
| `src/pkw/types.py` | Interface contract (frozen) | S0 |
| `src/pkw/encoders/` | Donor and recipient encoder wrappers | S1 |
| `src/pkw/align/`, `src/pkw/metrics/` | Closed-form maps, controls, geometry metrics | S2 |
| `src/pkw/wm/`, `third_party/dino_wm/` | DINO-WM adapter | S3 |
| `src/pkw/active/` | CanViT canvas builder | S4 |
| `src/pkw/run/`, `scripts/`, `configs/exp/` | Experiment runners | S5 |
| `reports/`, `docs/blog/` | Figures and posts | S6 |
