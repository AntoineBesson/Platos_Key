#!/bin/bash
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1:00:00
# E1 PushT pose probe (pkw.run.e1_state_probe): does the map keep the T's exact pose?
# Uses the week-3 PushT maps (results/maps/pusht). Ask Antoine before submitting.
#   cd ~/pkw && sbatch --job-name=e1_state_probe --output=$HOME/pkw_jobs/%x_%j.out scripts/cluster/e1_state_probe.sh
set -euo pipefail
module purge 2>/dev/null || true; unset PYTHONPATH
export PATH=$HOME/.local/bin:$PATH UV_NO_SYNC=1 PYTHONUNBUFFERED=1
DATA=$HOME/pkw_data/data CKPT=$HOME/pkw_data/checkpoints
cd ~/pkw
git log --oneline -1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
uv run python -m pkw.run.e1_state_probe --ckpt-base "$CKPT" --data-dir "$DATA" \
    --donors ${DONORS:-dinov3 siglip2} --device cuda ${EXTRA:-}
echo JOB_OK
