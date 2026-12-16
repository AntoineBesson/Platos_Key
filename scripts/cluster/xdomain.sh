#!/bin/bash
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1:00:00
# Control (i): fit donor -> DINOv2 maps on ADE20K at the planning grid (pkw.run.xdomain), saved as
# results/maps/{pusht,wall}/{donor}_L-1_{map}@ade20k.pt. Then the pose readout reads them
# (EXTRA="--maps procrustes@ade20k ridge@ade20k" for e1_state_probe.sh) and the sweep phase
# e1_plan cross_domain plans with them. ADE is the folder e1_probe used. Ask Antoine.
#   cd ~/pkw && sbatch --job-name=xdomain --output=$HOME/pkw_jobs/%x_%j.out --export=ALL,ADE=<path> scripts/cluster/xdomain.sh
set -euo pipefail
module purge 2>/dev/null || true; unset PYTHONPATH
export PATH=$HOME/.local/bin:$PATH UV_NO_SYNC=1 PYTHONUNBUFFERED=1
DATA=$HOME/pkw_data/data CKPT=$HOME/pkw_data/checkpoints
cd ~/pkw
git log --oneline -1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
uv run python -m pkw.run.xdomain --ade-root "${ADE:?set ADE to ADEChallengeData2016}" \
    --donors ${DONORS:-dinov3 siglip2} --maps ${MAPS:-procrustes ridge} --tasks pusht wall --device cuda
echo JOB_OK
