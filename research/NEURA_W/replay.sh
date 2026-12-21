#!/usr/bin/env bash
# Run from research/NEURA_W. Use a clean checkout to retrain.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python controls.py
python learn.py 15001
seq 15002 15005 | xargs -P4 -n1 python learn.py
python audit.py
seq 15101 15130 | xargs -P6 -n5 python learn.py
python lock.py
seq 15101 15130 | xargs -P4 -n8 python measure.py
python stats.py --score
python sequence.py 15201
seq 15202 15205 | xargs -P4 -n1 python sequence.py
python temporal.py
seq 15301 15330 | xargs -P5 -n6 python sequence.py
python temporal.py --confirm
python recheck.py --raw --time
python stress.py
python edit_check.py
