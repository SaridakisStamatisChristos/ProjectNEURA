#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python world.py
python diagnose.py
python smoke.py
python train.py {17001..17005}
python evaluate.py pilot
python train.py {17101..17130}
python evaluate.py confirm
python population.py {17201..17205}
python culture_score.py pilot
python population.py {17601..17605}
python culture_score.py retry
python population.py {17301..17330}
python culture_score.py confirm
python stats.py
python recheck.py
