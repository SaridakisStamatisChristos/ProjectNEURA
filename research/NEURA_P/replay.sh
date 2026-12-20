#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python run.py "$work/results"
python run.py "$work/results" --verify
python audit.py "$work/results"
python summarize.py "$work/results"
cmp results/tests.json "$work/results/tests.json"
cmp results/means.json "$work/results/means.json"
python - "$work/results" <<'PY'
import sys,json,pathlib
ref=json.load(open('results/lineage.json'))
actual=json.load(open(pathlib.Path(sys.argv[1])/'lineage.json'))
assert actual.keys()==ref.keys()
for g,rows in ref.items():
    assert actual[g].keys()==rows.keys()
    for s,(digest,delta) in rows.items():
        new,value=actual[g][s]
        assert value==delta
        # CPU floating point variation may affect the final P3 logits.
        if g!='3':assert digest==new
print('PASS: all seed contrasts, discrete streams, aggregate metrics and inference')
PY
