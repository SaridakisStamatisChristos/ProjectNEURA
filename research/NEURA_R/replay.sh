#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python ../NEURA_N/n0_environment.py "$work/data"
python run.py "$work/results" "$work/data/dataset.json"
python run.py "$work/results" "$work/data/dataset.json" --verify
python audit.py "$work/results"
for name in means lineage; do
    cmp "results/$name.json" "$work/results/$name.json"
done
python - "$work/results/tests.json" <<'PY'
import json,sys,numpy as np
for a,b in zip(json.load(open('results/tests.json')),json.load(open(sys.argv[1])),strict=True):
    for k in a:assert np.allclose(a[k],b[k],rtol=0,atol=1e-10)
print('PASS: wire hashes, aggregate measures and paired statistics')
PY
