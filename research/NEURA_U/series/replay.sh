#!/usr/bin/env bash
# Run from research/NEURA_U in an extracted evidence bundle or a clean checkout.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
gcc -O3 -fPIC -shared p02/align.c -o p02/align.so
python p02/setup.py
for arm in old new; do python p02/launch.py "$arm" $(seq 14201 14205); done
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if [[ -f series/data/14101-3.npz ]]; then
    cp series/data/*.npz "$tmp/"
else
    seq 14101 14130 | xargs -P 5 -n 6 python series/train.py "$tmp"
fi
python series/evaluate.py "$tmp" $(seq 14101 14130)
python series/verify.py "$tmp" $(seq 14101 14130)
python series/stats.py "$tmp" --record
python series/details.py "$tmp"
python series/reach.py "$tmp"
for file in edits.json rows.json summary.json reach.json; do cmp series/data/"$file" "$tmp/$file"; done
python - "$tmp" <<'PY'
from pathlib import Path
import numpy as np,sys
for p in Path('series/data').glob('*-eval.npz'):
    with np.load(p) as a,np.load(Path(sys.argv[1])/p.name) as b:
        assert set(a.files)==set(b.files)
        for k in a.files:assert np.array_equal(a[k],b[k]),(p,k)
PY
