#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python run.py "$work/results"
python run.py "$work/results" --verify
python audit.py "$work/results"
for name in tests lineage means; do
    cmp "results/$name.json" "$work/results/$name.json"
done
echo 'PASS: full population replay matches every trace hash and aggregate'
