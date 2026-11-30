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

- Not started. Starts after S0 merges.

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
