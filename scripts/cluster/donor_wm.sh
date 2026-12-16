#!/bin/bash
#SBATCH --partition=P100   # the 3090 allows 4 CPUs per GPU: too few to feed the loader
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=36:00:00
# Control (c): train DINO-WM's predictor on a donor's own tokens (pkw.run.donor_wm). TASK, DONOR,
# EPOCHS, BATCH (default: the native checkpoint's; 32 needs ~18 GB, so BATCH=16 on a 16 GB P100),
# BPE (batches per epoch, the budget: EPOCHS x BPE batches), EXTRA. SMOKE=300 times 300 batches and writes timing.json (hours per epoch) in
# $CKPT/outputs/<task>_<donor>_wm, then stops: run it first to size the real job. The same
# EPOCHS with DONOR=dinov2 is the native reference with the same budget. Ask Antoine.
#   cd ~/pkw && sbatch --job-name=donor_wm --output=$HOME/pkw_jobs/%x_%j.out --export=ALL,TASK=pusht,DONOR=dinov3,SMOKE=300 scripts/cluster/donor_wm.sh
set -euo pipefail
module purge 2>/dev/null || true; unset PYTHONPATH
export PATH=$HOME/.local/bin:$PATH UV_NO_SYNC=1 PYTHONUNBUFFERED=1
DATA=$HOME/pkw_data/data CKPT=$HOME/pkw_data/checkpoints
cd ~/pkw
git log --oneline -1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
uv run python -m pkw.run.donor_wm train --task ${TASK:-pusht} --donor ${DONOR:-dinov3} \
    --ckpt-base "$CKPT" --data-dir "$DATA" --epochs ${EPOCHS:-10} ${SMOKE:+--max-batches $SMOKE} ${BATCH:+--batch-size $BATCH} ${BPE:+--batches-per-epoch $BPE} ${EXTRA:-}
echo JOB_OK
