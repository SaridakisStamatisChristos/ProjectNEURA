#!/usr/bin/env bash
# From research/NEURA_U in a clean checkout or an extracted bundle.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
gcc -O3 -fPIC -shared p02/align.c -o p02/align.so
python confirm/smoke.py
seq 14401 14430 | xargs -P 6 -n5 python confirm/fit.py
python confirm/check.py
seq 14401 14430 | xargs -P 5 -n6 python confirm/measure.py
python confirm/stats.py --score
python confirm/audit.py
