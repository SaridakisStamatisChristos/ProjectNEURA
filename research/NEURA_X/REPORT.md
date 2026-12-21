# NEURA v3 • Campaign X • 21 December 2026

**The agents learned the shallow task. Their messages did not reliably extend the learned relations to greater depth.** All three statistical tests failed their preregistered criteria. Results concern two specific visual chain tasks and a fixed six-bit channel.

## X0–X2

Each scene contained one binary-colored object per viewport and one to four binary-colored containers or directional links. Sender and receiver layouts varied independently. The sensor crops the focus, registers on a fiducial and thresholds colors. This is substantial supplied structure. Workers consume invariant rasters, with no explicit paths. The implementation uses randomized viewport order, local shifts and rotations. It does not expose a continuous unsegmented canvas. The topology is a path, with no branching.

The independent solver accepted 120 cross-layout targets and rejected 240 missing or duplicated targets. All 12,000 legal renders preserved the intended identity. A supplied stack encoder decoded all tested targets, demonstrating that the channel can carry the full path. The stack has access to a geometric parser and is a labeled positive control.

Both five-pair pilots passed. Thirty fresh paired lineages then trained only at depths one and two. Every trial used an exact terminal reward. There was no deeper feedback. The depth-two test swapping the color attachment while holding the object and relation counts fixed reached 100% in both worlds. The two-choice test alone says little about a general parsing mechanism.

| Depth | Options | Boxes | Directed links | Uniform | Local shortcut | Count shortcut |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 100% | 100% | 25% | — | — |
| 2 | 8 | 100% | 98.33% | 12.50% | — | — |
| 3 | 16 | 50.00% | 49.17% | 6.25% | 50% | 50% |
| 4 | 32 | 24.38% | 24.69% | 3.13% | 25% | 31.25% |

The local observer knows the object and two nearest relation colors. The count observer knows the object and the number of each color. Both choose uniformly among compatible alternatives. The table gives their exact expected accuracy. Each depth has 64 trials per target per lineage. Repeated renderings are not independent units of inference.

## X3–X5

All learned packet fragments were fitted using shallow cases only. Each depth-three evaluation used 144 eligible source and donor pairs per lineage and world. Depth four used 672. The transfer operation replaces the central object and first relation, keeping every exterior color fixed. Joint success requires correct original selection, an actual packet change and exact destination selection on the same tray.

| World and depth | Joint success | Random edit | Whole donor | Exterior preserved | Edited packet absent or ambiguous |
|---|---:|---:|---:|---:|---:|
| Boxes 3 | 14.81% | 3.43% | 6.62% | 48.36% | 96.27% |
| Boxes 4 | 4.27% | 1.06% | 2.42% | 23.97% | 96.71% |
| Links 3 | 16.76% | 3.98% | 7.59% | 47.92% | 98.26% |
| Links 4 | 3.93% | 0.95% | 2.40% | 24.14% | 98.82% |

Ambiguity is an observer diagnostic against the frozen sender inventory. Listeners were forced to choose. Exterior preservation includes unchanged messages. The mean per-lineage minimum joint rate was 2.51%, below the required 50%.

| Test | Paired gain in percentage points | 95% interval | Positive lineages | Holm p |
|---|---:|---:|---:|---:|
| X3, worst transfer across worlds and depths | −7.60 | −9.17 to −6.46 | 0/30 | 1 |
| X4, worst edit gain over stronger control | −0.44 | −1.67 to 0.73 | 15/30, one tie | 1 |
| X5, worst links transfer | −6.77 | −8.13 to −5.94 | 0/30 | 1 |

Each minimum is taken within a paired lineage before averaging. X5 overlaps with X3. These are dependent tests using the original 11-test family with three unrun hypotheses at p = 1. No bounded hierarchical reuse claim is supported.

## What broke at greater depth

Post hoc, the object and first two relations were simultaneously correct on 97.71% of depth-four box trials and 98.33% of link trials. The outermost relation was correct on 50.31% and 49.79%. Changing that relation alone altered 15.00% of box messages and 3.75% of link messages. The average sender used only 9.60 and 8.47 distinct packets for 32 targets.

The dense encoder attaches separate weights to each pixel. Depths three and four activate 47 previously unused input coordinates for boxes and six for links. For both roles, every weight at these coordinates exactly matched initialization. Masking the newly active pixels left depth-four performance near 25% in both worlds. This design confounds deeper structure with previously untrained sensory inputs. It cannot discriminate a failure of perception from a failure of relational reuse.

## Exploratory direct-exposure control

After seeing the negative results, we froze a separate five-lineage comparison. Both arms trained for 200,000 decisions per model. The extra arm saw all four depths and full candidate sets during training. These are familiar targets with changed layouts. They are excluded from the three statistical tests above.

| Task | Shallow-only training at depth 3 test | Direct exposure at depth 3 | Shallow-only training at depth 4 test | Direct exposure at depth 4 |
|---|---:|---:|---:|---:|
| Boxes | 50.00% | 100% | 24.38% | 85.00% |
| Links | 50.00% | 93.75% | 25.00% | 87.50% |

Direct exposure makes the finite task learnable. Training also changed candidate set frequencies. A next diagnostic could vary the visual location of a shallow relation during training so all relevant coordinates receive updates without revealing deeper paths.

## Evidence and reproduction

Five paired pilots (500,000 decisions), 30 paired confirmation lineages (12 million) and five additional paired controls with two training regimes (4 million). Total 16.5 million excluding a duplicate rerun of one matched pair. That rerun exactly reproduced both 200k logs and final weights. The initial confirmation launch stopped after 25 models because a draft checker shadowed a dependency during worker import. Only missing runs resumed. A directory error in the optional rerun was corrected before the successful duplicate. No excluded results. See incident.log.

From the Series 04 root run sha256sum -c NEURA_X/SHA256SUMS. From NEURA_X run bash replay.sh with Python 3.12.16 and NumPy 2.3.5. The archive checks saved models, logs and evaluation arrays. The research branch can retrain from scratch. Numerical environments can differ. Use python repeat.py for the matched rerun. The independent checks within this project include regenerated training rewards, alternate greedy inference, reconstruction of choice positions, semantic scoring and statistical checks. External replication remains open.

Protocol c92885e, pilot d6b137f, scoring 28fb52d, primary results and follow-up protocol a1b67ef.
