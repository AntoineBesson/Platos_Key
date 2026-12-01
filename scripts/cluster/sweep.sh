#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
# One array task of a sweep written by `python -m pkw.run.sweep <exp> --write` (docs/cluster.md).
# JOBS: path of jobs.jsonl or preps.jsonl; the array index picks the line. Submit only with
# Antoine's go: the launcher prints the exact sbatch commands and the GPU-hour estimate.
set -euo pipefail
: "${JOBS:?}"
module purge 2>/dev/null || true; unset PYTHONPATH
export PATH=$HOME/.local/bin:$PATH UV_NO_SYNC=1 PYTHONUNBUFFERED=1
DATA=$HOME/pkw_data/data CKPT=$HOME/pkw_data/checkpoints
cd ~/pkw
git log --oneline -1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if grep -q point_maze <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$JOBS"); then
  export MUJOCO_PY_NVIDIA_LIB=/usr/lib64  # mujoco-py from scripts/cluster/setup_mujoco.sh
  export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:$HOME/.mujoco/pkw_gl/lib:/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
fi
uv run python -m pkw.run.sweep --run-line "$JOBS" "$SLURM_ARRAY_TASK_ID" \
    --ckpt-base "$CKPT" --data-dir "$DATA"
echo JOB_OK
