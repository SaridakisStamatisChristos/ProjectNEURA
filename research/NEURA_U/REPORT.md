# NEURA v3 • U2 pilot 01 • 21 December 2026

**Decision.** U0, V0 and U1 passed their execution checks. U2 remains partial. Do not start the 30-lineage confirmation yet. No persuasive evidence of reliable communication emerged in this feasibility run. No trained policy was evaluated on withheld targets.

[Protocol](PROTOCOL.md) 8a0be908f29fa88c470b22c62dc80f5804baab93. Split commit 77670c2e445eae3d1f81219a438677676cad45fa. Implementation and results a41b9e1b1fa1a2bba4304c11f80b0a2d6232d9ee. [Scoped CI](https://github.com/SaridakisStamatisChristos/ProjectNEURA/actions/runs/50730747621) checks controls, gradients and the diagnostic. Full learning replay ran locally.

## Controls

Each of 35 independently permuted splits contains 40 training, eight development and 16 withheld targets. Every attribute appears five, one and two times respectively. [Commitments](../NEURA_V/manifest.json) are procedural. The trusted evaluator can reconstruct assignments. All 64 objects occur as candidates. Checks compared every action against the reference over 35 pairs of shuffled and reversed trays. The evaluator rejected malformed packets, injected answer fields and altered replays. The oracle uses supplied indices. The memorizer succeeds on all familiar cases and fails on all held-out cases. These controls do not establish learned image recognition.

## Pilot results

Five independent pairs completed 50,000 sampled training trials each. Counts below are correct choices out of 2,560 per frozen policy. Shuffling permutes packets within evaluation batches. Constant supplies 000. Neither substitutes for the trained silent control planned for U3.

| Seed | Intact | Shuffled | Constant | Distinct packets | Most common count |
|---|---:|---:|---:|---:|---:|
| 14001 | 49 | 38 | 40 | 4 | 1732 |
| 14002 | 54 | 46 | 37 | 10 | 1215 |
| 14003 | 56 | 57 | 44 | 3 | 2551 |
| 14004 | 107 | 47 | 37 | 5 | 2169 |
| 14005 | 60 | 40 | 53 | 6 | 1901 |
| Total | 326 | 228 | 211 | | |

Intact accuracy 2.55%, shuffled 1.78%, constant 1.65%. Uniform tray choice is 1.5625%. Always choosing one known familiar object with perfect recognition would yield 2.50%. The intact minus shuffled difference of 0.77 percentage points is small and concentrated in 14004. All seeds retained. No inferential test or grammar claim. [Packet histograms and learning curves](pilot.json).

Images are 12×12 with randomized translation, horizontal shear as an orientation proxy and illumination. Each agent applies local mean and diagonal contrast filters, followed by its own learned 32-unit tanh image projection. The sender samples three four-way actions. The receiver scores each candidate by a dot product with its final recurrent state. Spawned workers receive only the declared observation and terminal reward during learning. No gradients or weights cross between agents. Checkpoint export occurs after evaluation.

An exploratory supervised ridge probe trained on 8,000 labeled familiar images per seed recognized 25.84% of sender images. With the true target ID supplied through a perfect six-bit code, the corresponding supervised tray scorer selected 18.01% correctly. This shows some usable visual information but weak discrimination with these features. It does not isolate a unique cause of collapse.

## Reproduction

From research/NEURA_U run **bash replay.sh** with Python 3.12.16 and NumPy 2.3.5. Run **python diagnose.py** for the separate supervised check. All 35 numerical derivatives, 288,400 reward records and frozen policy decisions passed local audit. Replay regenerated every saved array exactly on this host. Other numerical environments can diverge during training. An initial audit started before seed 14004 was saved and stopped on a missing file. The completed audit used the original five runs. Total first-run wall time across pairs was 50.88 seconds including evaluation and saving. The private evidence ZIP contains all traces, regeneration code, split manifest and final weights. No optimizer resume state is implied.

## Next experiment

Freeze a second pilot with fresh pilot seeds and change only the image representation. Compare against this architecture on the same fresh seeds. Keep the 64-way tray, six-bit wire and terminal reward fixed. Use supervision solely in the observer diagnostic. Require a reproducible familiar advantage before expanding compute. Keep confirmation seeds 14101–14130 and the learned V1 evaluation untouched.
