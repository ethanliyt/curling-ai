#!/bin/bash
#SBATCH -J curl-train
#SBATCH -p shared
#SBATCH -t 0-01:00
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -o logs/train_%j.out
# Trains the value network for shot $STAGE from all its part files.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.12.11-fasrc01 >/dev/null 2>&1 || true
source venv/bin/activate
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_${SLURM_JOB_ID}"
MODELS=${MODELS:-models}
python tools/m5_train.py --stage "$STAGE" --data "data/m5/s${STAGE}_part*.npz" \
  --out "$MODELS/v$(printf %02d "$STAGE").npz"
