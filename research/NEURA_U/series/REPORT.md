# NEURA v3 • Series 01 • 21 December 2026

**Familiar signaling supported provisionally. No evidence of productive recombination.** The 30 independent pairs made 36,288 correct choices out of 76,800 familiar trials and zero out of 30,720 held-out trials. Each object was rendered 64 times. Rendering is deliberately normalized, so the 30 pairs are the units of inference. These numbers measure first choices within a closed visual world.

## Pilot and scope

The original pilot remains in the parent directory. Pilot 02 matched targets and trays in all five pairs. Intact accuracy rose from 3.06% to 44.50%, while shuffled scores rose from 2.10% to 2.49%. A privileged observer probe on the aligned representation reached 100% sender recognition and 83% tray accuracy. The agents received no labels. The supplied two-band brightness filter and half-image alignment remove the renderer's variation. The learned image projection is dense, a deviation from the initial convolutional design. The agents learned which messages to use given that perceptual assistance.

## Training and causal test

All 30 lineages completed six arms of 200,000 decisions each, 36 million total, plus 500,000 in Pilot 02. Summed training time across confirmation arms was 1,719.35 seconds with overlapping processes. Primary policies have 7,040 stored parameters together, flat 8,960 and silent 3,456. Some recurrent weights are idle for single-step senders. See data/rows.json for curves in blocks of 10,000 and all lineage scores. No primary single-message collapse. Largest message share averaged 15.42%.

Familiar accuracy was 47.25% both initially and with fresh rendering seeds. Silent and constant each achieved 2.50%, shuffled 2.45%, random 2.55%. The paired gain over the stronger silent or shuffled score was 44.64 percentage points, 95% bootstrap interval 40.89–48.15, positive in 30/30, Holm-adjusted p = 1.02e-8. Eleven planned tests, eight outstanding. The nominal 1/64 random-choice baseline is weaker than choosing a familiar object.

| Packets available | Accuracy | Ceiling | Fraction of ceiling | Mean distinct packets | Mean colliding object pairs out of 780 |
|---|---:|---:|---:|---:|---:|
| 4 | 10.00% | 10% | 100% | 4.00 | 244.4 |
| 16 | 30.50% | 40% | 76.25% | 12.67 | 85.67 |
| 64 | 47.25% | 100% | 47.25% | 20.87 | 42.6 |
| 256 | 52.17% | 100% | 52.17% | 24.17 | 32.3 |
| Flat 64 | 36.42% | 100% | 36.42% | 15.70 | 66.27 |

Four symbols beat three on familiar objects in 16/30 lineages. This does not isolate a memorization mechanism. Only the primary and flat learned senders were tested for transfer.

## Held-out evidence

All learned and replay baselines scored zero. The primary fell 50 percentage points below the privileged one-attribute bound (95% interval −50 to −50, adjusted p = 1). The bound is analytic. It is not the measured performance of a competing agent. Rules fitted to familiar messages with size selected on development changed 94.90% of packets. Zero of 61,440 edits satisfied joint success. The initial choice already failed in every case. Both controls also scored zero, all ties, gain interval 0–0 and adjusted p = 1. This test cannot isolate edit quality.

An exploratory enumeration of all 64 packets per frozen listener found only 14/480 withheld target-lineage combinations could even tie for first. Senders reused familiar packets on 443/480. In data/reach.json each row counts reachable familiar, development and test objects, then reused test packets. Training always presented unseen targets as distractors. See the separate V4 diagnostic for an exposure comparison.

## Reproduction and limits

From research/NEURA_U run bash series/replay.sh using CPython 3.12.16, NumPy 2.3.5, OpenBLAS 0.3.30, Linux x86_64, GCC 14.2.0. Use the archive to replay from frozen weights or a clean checkout to retrain. Numerical environments can diverge. Run python series/repeat.py to repeat the first primary training run against its saved arrays. Verify SHA256SUMS from the archive root.

All 36 million rewards were checked against regenerated trays. An alternate forward implementation matched the saved decisions, a scalar search reproduced edit rules, and a second statistics calculation matched the contrasts. Full evaluation replay matched all saved decision arrays. One primary retraining reproduced every logged value and final weight. These are in-project checks. External replication remains open. Pilot concurrent console output was replaced in the archive by clean audit logs. The synthetic scorer fixture initially attempted to use a sender in the silent arm and was corrected before scoring. No confirmation exclusions.
