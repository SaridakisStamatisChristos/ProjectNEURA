# NEURA — Emergent Machine Language Experiment | v1.0

**Status:** bounded executable research qualification, not a publication-ready claim of natural language emergence.

The main corpus contains 85 Alpha/Beta training segments (including 15 dependent warm-start segments), 30 Gamma training runs (15 gradient-feedback and 15 reward-only), five novel-task receivers, and 25 cross-play evaluations. The separately preserved 50-run pilot precedes exact-forward channel hardening and is not an independent replication or counted in the 85. The main corpus contains 2,448,000 Alpha/Beta training messages, plus evaluation and Gamma traffic. All source states and integer/float messages are archived.

## Reproduction

Use a new copy of this directory for reruns, to preserve the original evidence. Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 were used. CPU only, one Torch thread. Install compatible CPU PyTorch and dependencies (see requirements.txt). No LLM service, network, GPU, pretrained model, or proprietary hidden states are used. Exact portability to other Python/PyTorch versions is not qualified.

```bash
python experiment.py
python replicate.py
python extended.py
python analyze.py
python structure.py
python verify.py
python verify_extended.py
```

`experiment.py` resets the main results ledger; `--only` is for scratch experiments and overwrites that ledger. The full sequence regenerates the 85 main segments. `replicate.py` appends 15 post-discovery runs, replacing any previous replication rows. `extended.py` generates lexical inference, reward-only Gamma, cross-play and new tasks. Verification scripts independently recompute metrics and replay NumPy model inference. Training reproducibility on another host is not yet demonstrated.

## Archive map

- `docs/RESEARCH_SPECIFICATION.md`: experimental design and constraints.
- `docs/RESEARCH_REPORT.md`: measured results, bounded mathematical argument, negative findings, evidence status.
- `docs/LITERATURE_AND_NOVELTY.md`: prior-art map and novelty limitation.
- `docs/INDEPENDENT_VERIFICATION.md`: separation and assurance limitations.
- `docs/CONTINUATION.md` and `checkpoint.json`: next campaign and evidence checkpoint.
- `experiment.py`, `replicate.py`, `extended.py`: train separate computational networks.
- `analyze.py`, `structure.py`: observer metrics, charts, inferred dictionaries and cross-seed structural diagnostics.
- `verify.py`, `verify_extended.py`: separate evaluation implementations.
- `results/runs.json`: every main run and intervention score; `summary.json` aggregate means/SD/min/max; `run_metrics.csv` flat dataset; `extended.json` language transmission, cross-play and novel tasks; `structure.json` unigram/bigram counts, positional entropy, total correlation and cross-run distance correlation.
- `results/all_specimens.csv`: every evaluated state and original message for the compositional gradient and reward experiments; `results/observer.json` and `extended.json`: learned lexical hypotheses.
- `logs/*.npz`: training state, actual sent symbol IDs/continuous vectors, receiver prediction and reward; evaluation states and masks, messages, predictions and interventions. Gamma logs store a fixed repeated training batch once and each step's predictions/actions. Novel-task logs contain source states, frozen messages, target predicates and receiver outputs.
- `models/*.pt`: saved sender/receiver state dictionaries, Gamma and task-head weights; use `weights_only=True`.
- `figures/*.png`: empirical charts.
- `pilot_v0/`: preserved prior implementation and complete pilot results/logs/models/figures. Do not mix the pilot into independent-seed statistics.
- `SHA256SUMS`: package integrity manifest (all files except itself).
