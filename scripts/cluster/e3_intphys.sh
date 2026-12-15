#!/bin/bash
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=8:00:00
# E3 (pkw.run.e3_intphys): V-JEPA 2 as recipient, IntPhys dev (O1-O3). INTPHYS is the dev folder
# (holds O1 O2 O3). The dev set (about 11 GB) is best unpacked on node-local scratch inside the job
# to keep the home quota free: set TARBALLS to the downloaded archives and it is unpacked in
# $TMPDIR. SMOKE=1 scores 2 sets per half only. Ask Antoine before submitting.
#   cd ~/pkw && sbatch --job-name=e3 --output=$HOME/pkw_jobs/%x_%j.out --export=ALL,TARBALLS="<a.tar.gz b.tar.gz c.tar.gz>" scripts/cluster/e3_intphys.sh
set -euo pipefail
module purge 2>/dev/null || true; unset PYTHONPATH
export PATH=$HOME/.local/bin:$PATH UV_NO_SYNC=1 PYTHONUNBUFFERED=1
DATA=$HOME/pkw_data/data CKPT=$HOME/pkw_data/checkpoints
cd ~/pkw
git log --oneline -1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ -n "${TARBALLS:-}" ]; then
  SCRATCH=${TMPDIR:-/tmp}/intphys_$SLURM_JOB_ID; mkdir -p "$SCRATCH"
  for t in $TARBALLS; do tar -xzf "$t" -C "$SCRATCH"; done
  INTPHYS=$(dirname "$(find "$SCRATCH" -maxdepth 3 -type d -name O1 | head -1)")
  trap 'rm -rf "$SCRATCH"' EXIT
fi
uv run python -m pkw.run.e3_intphys --intphys-root "${INTPHYS:?set INTPHYS or TARBALLS}" \
    --donors ${DONORS:-dinov3 siglip2 dinov2} --device cuda ${SMOKE:+--max-sets 2} ${EXTRA:-}
echo JOB_OK
