#!/bin/bash
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1:30:00
# Control (h): PushT agent / block mask readout with the E1 PushT maps (pkw.run.e1_mask_probe).
# Needs the PushT maps in results/maps/pusht (fitted; mlp and the floors included). Ask Antoine.
#   cd ~/pkw && sbatch --job-name=e1_mask_probe --output=$HOME/pkw_jobs/%x_%j.out scripts/cluster/e1_mask_probe.sh
set -euo pipefail
module purge 2>/dev/null || true; unset PYTHONPATH
export PATH=$HOME/.local/bin:$PATH UV_NO_SYNC=1 PYTHONUNBUFFERED=1
DATA=$HOME/pkw_data/data CKPT=$HOME/pkw_data/checkpoints
cd ~/pkw
git log --oneline -1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
uv run python -m pkw.run.e1_mask_probe --ckpt-base "$CKPT" --data-dir "$DATA" \
    --donors ${DONORS:-dinov3 siglip2} \
    --maps ${MAPS:-procrustes ridge mlp random_orthogonal shuffled_procrustes} --device cuda ${EXTRA:-}
echo JOB_OK
