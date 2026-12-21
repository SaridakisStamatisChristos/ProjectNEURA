#!/usr/bin/env bash
# Run from research/NEURA_U
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p triples/data triples/confirm/data
python triples/controls.py
if [[ ! -f triples/data/14501-3.npz ]]; then
    python triples/learn.py 14501
    seq 14502 14505 | xargs -P4 -n1 python triples/learn.py
fi
python triples/measure.py
seq 14551 14580 | xargs -P6 -n5 python triples/confirm/batch.py
python triples/confirm/score.py audit
seq 14551 14580 | xargs -P5 -n6 python triples/confirm/score.py
python triples/confirm/summary.py --verify
