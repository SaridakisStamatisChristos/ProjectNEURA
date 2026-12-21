#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
gcc -O3 -fPIC -shared p02/align.c -o p02/align.so
mkdir -p v4/data
python v4/parts.py
if [[ ! -f v4/data/14301-exposed.npz ]]; then
    python v4/run.py 14301
    seq 14302 14305 | xargs -P 4 -n 1 python v4/run.py
fi
python v4/eval.py
python v4/shuffle.py
