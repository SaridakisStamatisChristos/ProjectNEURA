#!/usr/bin/env bash
# From research/NEURA_X, using CPython 3.12.16 and NumPy 2.3.5
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python controls.py
python smoke.py
python learn.py 16001
seq 16002 16005 | xargs -P4 -n1 python learn.py
python probe.py
seq 16101 16130 | xargs -P6 -n5 python learn.py
python exchange.py lock
seq 16101 16130 | xargs -P5 -n6 python exchange.py
python tracecheck.py
python stats.py
python diagnose.py
python support.py
seq 16201 16205 | xargs -P5 -n1 python exposure.py
python exposure.py score
