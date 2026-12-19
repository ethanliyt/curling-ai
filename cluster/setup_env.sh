#!/bin/bash
# One-time setup on FASRC (run on a login node): Python env for the curling AI training.
set -euo pipefail
cd "$(dirname "$0")/.."
module load python/3.12.11-fasrc01 >/dev/null 2>&1 || module load python >/dev/null 2>&1 || true
python3 -m venv venv
source venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet numpy scipy numba
pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
python -c "import numpy, numba, scipy, torch; print('env ok: numpy', numpy.__version__, 'numba', numba.__version__, 'torch', torch.__version__)"
