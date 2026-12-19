#!/bin/bash
#SBATCH -J curl-gen
#SBATCH -p serial_requeue,shared
#SBATCH -t 0-01:00
#SBATCH --mem-per-cpu=1500M
#SBATCH -o logs/gen_%A_%a.out
# Generates PER training positions for shot $STAGE (array task = one part file).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.12.11-fasrc01 >/dev/null 2>&1 || true
source venv/bin/activate
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"   # node-local: shared NFS caches go stale
MODELS=${MODELS:-models}
python -m engine.selfplay --stage "$STAGE" --n "$PER" --workers "$SLURM_CPUS_PER_TASK" \
  --models "$MODELS" --out "data/m5/s${STAGE}_part${SLURM_ARRAY_TASK_ID}.npz" \
  --seed $(( STAGE * 10007 + SLURM_ARRAY_TASK_ID ))
