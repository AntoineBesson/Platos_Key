#!/bin/bash
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:00:00
# E0 on the school cluster (docs/cluster.md): DINO-WM planning with the released checkpoint.
#
#   cd ~/pkw && sbatch --job-name=e0_pusht --output=$HOME/pkw_jobs/%x_%j.out \
#       --export=ALL,TASK=pusht,N_EVALS=50 scripts/cluster/e0.sh
#
# PLANNER: mpc_cem (default) | cem (open loop).
# TASK: pusht | wall | point_maze.  N_EVALS: episodes (the paper uses 50).  SEED: default 99.
# CHECK=1 runs the identity-swap check on the real checkpoint first.  EXTRA: Hydra overrides.
set -euo pipefail
: "${TASK:?}"
N_EVALS=${N_EVALS:-50}; SEED=${SEED:-99}; EXTRA=${EXTRA:-}; PLANNER=${PLANNER:-mpc_cem}
module purge; unset PYTHONPATH
export PATH=$HOME/.local/bin:$PATH UV_NO_SYNC=1 PYTHONUNBUFFERED=1
DATA=$HOME/pkw_data/data CKPT=$HOME/pkw_data/checkpoints
cd ~/pkw
git log --oneline -1; git -C third_party/dino_wm log --oneline -1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
case "$TASK" in wall) M=wall_single ;; *) M=$TASK ;; esac
if [ "$TASK" = point_maze ]; then  # mujoco-py built by scripts/cluster/setup_mujoco.sh
  export MUJOCO_PY_NVIDIA_LIB=/usr/lib64
  export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:$HOME/.mujoco/pkw_gl/lib:/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
fi
if [ "${CHECK:-0}" = 1 ]; then
  uv run python -m pkw.wm.check_identity --ckpt-dir "$CKPT/outputs/$M" --data-dir "$DATA" \
      --out "results/e0/identity_$TASK.json"
fi
uv run python -m pkw.wm.e0 --task "$TASK" --ckpt-base "$CKPT" --data-dir "$DATA" \
    --seed "$SEED" --n-evals "$N_EVALS" --planner "$PLANNER" \
    --run-id "${TASK}_${PLANNER}_n${N_EVALS}_s${SEED}_${SLURM_JOB_ID}" $EXTRA
echo JOB_OK
