# NEURA v1.2 — Campaign K: robust, productive and population-level communication

**Status:** bounded experimental programme executed, partial scientific qualification; no claim of full language emergence or external independent replication. Historical v1.1 is included byte-for-byte, and contains v1.0. All runs were real CPU computations. See `docs/REPORT.md`, `docs/PROTOCOL.md`, `docs/LITERATURE.md`, `docs/QUALIFICATION.md`, `checkpoint.json`, `results/summary.json`, and the figures. `results/specimen.json` contains the complete 64-state message/prediction table for a preserved compositional lineage.

## Reproduction

Run in a separate extracted working copy; trainers overwrite output files of the same name. Tested on Linux x86_64, Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, matplotlib 3.10.8. No network is needed after dependency installation. Windows/macOS execution is not qualified. The parent ZIP is read directly, never modified.

```sh
cd NEURA_K
python -m pip install -r requirements.txt
python k_graph.py
python k_channels.py
python k_population.py --parent ../history/NEURA_Research_Package_v1.1.zip
python k_turnover.py
python k_matched.py
python k_free.py
python k_dialogue.py
python k_verify.py ../history/NEURA_Research_Package_v1.1.zip
python k_dialogue_verify.py
python k_analyze.py
python k_verify_extra.py ../history/NEURA_Research_Package_v1.1.zip
python k_finalize.py
```

`k_matched_free_attempt.py` and the three `matched_*failure.txt` files document failed exploratory verification attempts; they are not passing tests and are not part of the rerun path. The rebased local oracle and nonasserting free-running experiments explicitly replace those failed test contracts with narrower, separate claims. Raw messages, receiver actions, training state indices, evaluation predictions, parameters, and (where used) noise masks or received symbols are in `logs/` and `models/`. The supervised population uses fixed teaching pairs, with training traces sampled every 20 steps; there are no unlogged changing teacher messages between steps.

Run `sha256sum -c SHA256SUMS` after extraction (or use Python hashlib on platforms without sha256sum). ZIP CRC and both historical manifests were independently checked. The manifest excludes itself and caches.
