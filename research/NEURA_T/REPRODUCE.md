# Reproduction and integrity

Use a full clone of the research branch. Snapshot d6fe40e7dbac4086ac559a33dd1ba31aa0e77285 is fixed inside graph.py. Initial [matrix](https://github.com/SaridakisStamatisChristos/ProjectNEURA/actions/runs/50668975391) at 9093463fa5f9ff5832463c9ea2a7f454bbbd152e passed Ubuntu 24.04 with Python 3.12.16 and Windows 2025 with Python 3.12.10. Both used NumPy 2.3.5. See ubuntu.log and windows.log. The follow-up pins both Python patch versions, adds direct S comparison and checks workflow provenance on Linux. Use a fresh virtual environment. From research/NEURA_T run the following in Bash.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.3.5
python replicate.py pilot
python replicate.py confirm
python audit.py
python finite.py
python compare.py
python graph.py
python integrity.py
```

The two phase files store correct counts per 256 trials in sender-major order, omitting same-family pairs, in identity, active and passive order. The first four Python scripts also work in the offline package without Git. compare.py needs the adjacent S source. graph.py requires full Git history, reproduces graph.json from committed bytes and checks graph.sha256. Graph source_blobs keys are source commits. Their values map candidate code and workflow paths to Git blob IDs. Restrict by gate and inspect the workflow for the exact entry point. files contains SHA-256 values for evidence at the snapshot. raw links each original artifact to its own generating run and commit. Historical sources are under the versioned roots in the snapshot. A–I use the original report ledger. The original source history before import cannot be inferred. Runtimes records declarations, not a reconstruction of every original machine. Early ubuntu-latest environments without a version record remain unknown. No retroactive pins.

## Restoration

Extract the three private M–O recovery volumes listed in [EVIDENCE](../../docs/EVIDENCE.md) into a common directory of numeric ZIPs. Keep these ZIPs intact. Unpack each private O+, P, Q, R and S evidence package separately under a second directory as NEURA_O_PLUS and NEURA_P through NEURA_S. Run **python restore.py RAW_DIRECTORY SECOND_DIRECTORY**. restore.log records the original local check of the 45 inner ZIPs and five unpacked manifest sets. The check used retained copies. It did not download the private outer volumes again. The M0 historical nested release verification is inherited. T rechecked all 200 curated files. Do not equate this with fresh training of A–S. The O+ manifest is in the private package. Public project paths alone cannot reproduce that restoration step.

## Distribution review

The project has no approved general redistribution license. Generated finite objects and numeric results in this candidate require no third-party training corpus. The M5 dependency record identifies MIT-licensed EGG and an upstream fixture convention mismatch. No EGG source, upstream datasets, Python, NumPy binaries or private raw volumes are bundled here. T scripts use Python standard library and NumPy. Keep upstream notices if redistributing third-party packages later. The candidate is for internal review. License selection and clearance of the historical packages remain with the owner. No independent organization, external author, dependency-root attestation or external audit identity was obtained.
