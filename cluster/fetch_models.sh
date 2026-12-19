#!/bin/bash
# From the Mac: download trained value networks into ./models (the engine picks them up).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
rsync -az -e "ssh -o BatchMode=yes" 'fasrc:curling-ai/models/' models/
ls -la models
