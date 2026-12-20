#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/o3" "$work/o4"
python ../NEURA_O/o3_exposure.py --out "$work/o3" > "$work/o3.log"
python ../NEURA_O/o4_transfer.py --out "$work/o4" --o3 "$work/o3" > "$work/o4.log"
python run.py "$work/o4" "$work/results"
python verify.py "$work/o4" "$work/results"
for name in bounds pilot confirm replication tests; do
    cmp "results/$name.json" "$work/results/$name.json"
done
echo 'PASS: saved numerical reports match clean replay'
