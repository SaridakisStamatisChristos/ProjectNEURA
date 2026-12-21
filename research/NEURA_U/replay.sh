set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python pilot.py "$work" 14001 14002 14003 14004 14005
python audit.py "$work"
if [[ -d raw ]]; then
python - "$work" <<'PY'
import sys,numpy as np
for seed in range(14001,14006):
    with np.load(f'raw/{seed}.npz') as original,np.load(f'{sys.argv[1]}/{seed}.npz') as repeat:
        assert set(original.files)==set(repeat.files)
        for k in original.files:assert np.array_equal(original[k],repeat[k]),(seed,k)
print('All local arrays identical')
PY
fi
