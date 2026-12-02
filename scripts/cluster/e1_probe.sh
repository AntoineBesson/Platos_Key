#!/bin/bash
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
# E1 segmentation stitching test (pkw.run.e1_probe) on ADE20K. Ask Antoine before submitting.
#   cd ~/pkw && sbatch --job-name=e1_probe --output=$HOME/pkw_jobs/%x_%j.out scripts/cluster/e1_probe.sh
# Downloads ADEChallengeData2016 (about 0.9 GB) into ~/pkw_data/ade20k on first use.
set -euo pipefail
module purge 2>/dev/null || true; unset PYTHONPATH
export PATH=$HOME/.local/bin:$PATH UV_NO_SYNC=1 PYTHONUNBUFFERED=1
ADE=$HOME/pkw_data/ade20k/ADEChallengeData2016
if [ ! -d "$ADE/images/validation" ]; then
  mkdir -p "$HOME/pkw_data/ade20k" && cd "$HOME/pkw_data/ade20k"
  curl -fL -o ADEChallengeData2016.zip http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip
  unzip -q ADEChallengeData2016.zip && rm ADEChallengeData2016.zip
fi
cd ~/pkw
git log --oneline -1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
uv run python -m pkw.run.e1_probe --ade-root "$ADE" --donors ${DONORS:-dinov3 siglip2} \
    --device cuda ${EXTRA:-}
echo JOB_OK
