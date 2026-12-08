# NEURA Research Package v1.3 — Campaign L

Cumulative archive: historical v1.2 included byte-for-byte; it contains v1.1 and v1.0. All new experiments are real CPU executions. Start with `docs/REPORT.md`, `docs/PROTOCOL.md`, `docs/THEOREM.md`, `docs/QUALIFICATION.md`, `docs/LITERATURE.md`, `results/summary.json` and `checkpoint.json`. This package is a partially qualified research checkpoint, not a claim of full language emergence.

## Reproduction

Linux x86_64, Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, matplotlib 3.10.8. No GPU or network needed for the experiments after installing dependencies. Windows/macOS not qualified. Run in an extracted working copy; training overwrites outputs with same names.

```sh
cd NEURA_L
python -m pip install -r requirements.txt
python verify_history.py ../history/NEURA_Research_Package_v1.2.zip
python l_dialogue.py
python -c 'from l_dialogue import run; run("learned",True);run("oneway16",True)'
python l_graph.py
python l_alignment.py --parent ../history/NEURA_Research_Package_v1.2.zip
python l_noise.py
python l_verify.py
python l_identifiability.py
python l_analyze.py
```

The exact objective arms enumerate paths, so recorded distributions are not sampled conversations. The sampled dialogue extension records path and receiver actions for every training state/query, and retains exact entropy regularization; the graph and noise sampled modes record state/message/action or received messages. Source datasets and parameters stored in NPZ without pickle. Alignment trials store raw sources, anchor IDs, transforms and predictions. Verify `SHA256SUMS` with sha256sum or equivalent before reproducing, not after replacing outputs. See explicit limitations in QUALIFICATION.md.
