#!/bin/bash
# From the Mac: sync the engine to FASRC, set up the Python env once, launch the M5 pipeline.
# Needs an open `ssh fasrc` master connection (password + 2FA once).
#   bash cluster/deploy.sh                      # full run, shots 15..0
#   FIRST=15 LAST=14 PER=200 bash cluster/deploy.sh   # quick test of two stages
set -euo pipefail
cd "$(dirname "$0")/.."
SSH="ssh -o BatchMode=yes fasrc"
$SSH true || { echo "No open FASRC connection: run 'ssh fasrc' first (password + 2FA)."; exit 2; }
$SSH 'mkdir -p curling-ai'
rsync -azR -e "ssh -o BatchMode=yes" --exclude '__pycache__' --exclude '*.pyc' \
  engine tools/m5_train.py cluster fasrc:curling-ai/
$SSH 'cd curling-ai && { [ -x venv/bin/python ] || bash cluster/setup_env.sh; }'
if [ "${FIRST:-15}" = 15 ]; then
  # a full run starts clean: keep the previous models and data under a dated name
  $SSH 'cd curling-ai && ts=$(date +%Y%m%d-%H%M) && { [ ! -d models ] || mv models models_prev_$ts; } && { [ ! -d data/m5 ] || mv data/m5 data/m5_prev_$ts; }'
fi
$SSH "cd curling-ai && N_TASKS=${N_TASKS:-40} PER=${PER:-1000} CPUS=${CPUS:-8} FIRST=${FIRST:-15} LAST=${LAST:-0} bash cluster/run_pipeline.sh"
