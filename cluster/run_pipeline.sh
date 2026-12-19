#!/bin/bash
# Submit the whole backward-induction chain: for shot 15 down to 0, an array of data jobs then a
# training job; each stage waits for the previous stage's model (SLURM dependencies).
#   N_TASKS=40 PER=1000 CPUS=8 FIRST=15 LAST=0 bash cluster/run_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs data/m5 models
N_TASKS=${N_TASKS:-40}; PER=${PER:-1000}; CPUS=${CPUS:-8}; FIRST=${FIRST:-15}; LAST=${LAST:-0}
prev=${AFTER:-}
for (( s=FIRST; s>=LAST; s-- )); do
  dep=""; [ -n "$prev" ] && dep="--dependency=afterok:$prev"
  gen=$(sbatch --parsable $dep --array=0-$((N_TASKS-1)) -c "$CPUS" --export=ALL,STAGE=$s,PER=$PER cluster/gen.sbatch)
  tr=$(sbatch --parsable --dependency=afterok:$gen --export=ALL,STAGE=$s cluster/train.sbatch)
  echo "stage $s: data job $gen, train job $tr"
  prev=$tr
done
echo "submitted; watch with: squeue -u \$USER ; models appear in models/v15.npz ... v00.npz"
