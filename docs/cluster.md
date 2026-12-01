# Running on Antoine's school cluster (Slurm)

All GPU work runs here, not on the RTX 2060. Written by S3 on 30 Nov 2026.

## Access

- VPN first: outside the school network the gateway does not answer. Antoine connects it.
- SSH with the key made for Claude sessions on Antoine's PC:
  `ssh -i ~/.ssh/id_ed25519_cluster -o IdentitiesOnly=yes <user>@gpu-gw.enst.fr`
  (the login is in the PC session's memory, not in this repo).
- Never compute on the gateway: only `sbatch`, `squeue`, `git pull`, downloads and unzips.
- Partitions: `P100` (default, Tesla P100 16 GB, 2 days), `3090` (at most 4 CPUs per GPU), `CPU`.
  QoS: 36 h wall time, 4 running jobs per user. The P100 queue can be hours long in the evening;
  small requests (4 CPUs, 16 GB, short `--time`) get backfilled sooner.
- Compute nodes have internet (pip, torch.hub, Hugging Face).

## Layout on the cluster

| Path | What |
| --- | --- |
| `~/pkw` | this repo (public, https clone), with `third_party/dino_wm` checked out |
| `~/pkw/.venv` | `uv sync --extra cu126 --extra wm`, Python 3.12, torch 2.14.1+cu126 (P100 works) |
| `~/.local/bin/uv` | uv |
| `~/pkw_data/checkpoints/outputs/{pusht,wall_single,point_maze}` | DINO-WM released checkpoints (OSF `outputs.zip`) |
| `~/pkw_data/data/{pusht_noise,wall_single,point_maze}` | DINO-WM datasets (OSF), `DATASET_DIR` |
| `~/pkw_data/zips/` | the downloaded zips (5.8 GB, `dl.sh` refetches them) |
| `~/pkw_jobs/` | job logs and the setup / weights job scripts |

Set up once with a job (`~/pkw_jobs/setup.sh`): `uv sync --extra cu126 --extra wm`. Inside jobs,
always run with `UV_NO_SYNC=1` (or `uv run --no-sync`): a plain `uv run` re-syncs without the
`cu126` extra and pulls the PyPI torch built for CUDA 13, which has no P100 kernels.

## E0 jobs

```bash
cd ~/pkw && git pull --ff-only
sbatch -c 4 --mem=16G --time=0:45:00 --job-name=e0_pusht --output=$HOME/pkw_jobs/%x_%j.out \
    --export=ALL,TASK=pusht,N_EVALS=50,CHECK=1 scripts/cluster/e0.sh
```

`TASK` is `pusht`, `wall` or `point_maze`. `CHECK=1` first runs `pkw.wm.check_identity` on the
real checkpoint. Results land in `~/pkw/results/e0/<run_id>/`; copy `metrics.json` and
`config.yaml` back and log the run in `docs/EXPERIMENTS.md`.

PointMaze needs mujoco-py with MuJoCo 2.1 binaries, which the nodes (AlmaLinux 10, no GL
headers, no libOSMesa) do not have yet; see `docs/STATUS.md` (S3).

## Sweeps (S5)

Always ask Antoine before submitting: they may have their own jobs on the cluster.

```bash
cd ~/pkw && git pull --ff-only
uv run --no-sync python -m pkw.run.sweep e1_plan --phase smoke          # jobs + GPU-hour estimate
uv run --no-sync python -m pkw.run.sweep e1_plan --phase smoke --write  # + array files, sbatch lines
uv run --no-sync python -m pkw.run.sweep e1_plan --phase smoke --submit --max-parallel 2  # asks y/N
```

`--write` puts `jobs.jsonl`, `preps.jsonl` and `plan.txt` in `results/sweeps/<exp>_<phases>_<time>/`
and prints the two `sbatch` lines: a prep array (missing caches and map fits, one task per env)
and the job array with `--dependency=afterok` on it, throttled to `--max-parallel` running tasks
(`%N`). Each array task runs `scripts/cluster/sweep.sh`. Finished configs are skipped on the next
launch. Pool results with `python -m pkw.run.summary <exp>`.
