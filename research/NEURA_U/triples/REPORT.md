# V5 • Three-factor communication • 21 December 2026

**Messages helped with unfamiliar triples. Evidence for systematic recombination remains insufficient.** All three factors varied. Every pair of factor values occurred twice in training and twice in the held-out set. The agents learned only from terminal reward. We supplied the masks, textures, borders, alignment, brightness normalization, tray construction, communication capacity and model families.

## Five-lineage pilot

The first draft had 52 unique images because an outer mask obscured border differences. This failed a design check before any training. The frozen generator uses an inner mask and produces 64 distinct objects. An engineered decoder passed 4,096 trials. All 40 numerical gradient checks passed. The first whole-message worker launch stopped before sampling due to the transport name. The corrected run reused the completed recurrent model and all original seeds (incident.log). No scored runs were excluded.

Recurrent familiar accuracy averaged 67.76% versus 3.96% shuffled, with all five pairs improving. Held-out accuracy was 27.23% versus 2.74% shuffled and 17.42% whole-message. This cleared the familiar screen. The 30 confirmation seeds are disjoint.

## Confirmation

| Test | Recurrent | Recurrent shuffled | Whole-message | Whole-message shuffled |
|---|---:|---:|---:|---:|
| Familiar, 32 options | 78.32% | 3.81% | 61.32% | 3.95% |
| Unseen, 32 options | 28.54% | 2.51% | 20.91% | 2.49% |
| Unseen, 64 options | 5.21% | 0.22% | 0.10% | 0.02% |

Each cell covers 61,440 trials in 30 independent lineages. The unit of inference is the lineage. The same 32-way trials were shared between models. The feedforward alternative treats a whole packet as one learned category. The recurrent sender makes three decisions and the listener reads three digits sequentially. The families differ in parameters and optimization as well as message structure.

The primary gain over the whole-message model was 7.63 percentage points (paired 95% bootstrap 4.50–10.81, 24/30 positive, adjusted p = .000715). It missed the 10-point threshold. The secondary gain over shuffling was 26.02 points (23.42–28.79, 30/30 positive, adjusted p = 1.86e-9). It passed. Both tests used the V5 diagnostic family. Earlier V1 and V3 results stand.

A privileged observer given two factors and held-out membership has two compatible objects. In a random tray of 32 the alternative appears with probability 31/63, so expected accuracy under random tie breaking is 75.40%. Observed means were 75.25–75.40% depending on the missing factor. In the full tray the benchmark falls to 50%. Even partial knowledge can outperform our learners. The full tray also changes competition and exposes all familiar objects. The sharp drop limits conclusions about message structure. No direct semantic edits were tested in V5.

## Reproduction

Run bash triples/replay.sh from research/NEURA_U. All 500,000 pilot and 12 million confirmation training rewards were checked. Separate forward equations reproduced decisions. The confirmation verifier also reconstructs scores from selected positions and independently enumerates compatible candidates. See results.json and confirm/data/rows.json for per-lineage values. Raw records are in the Series 02 archive. Computation used Python 3.12.16 and NumPy 2.3.5 on CPU with one BLAS thread per process. No external replication is claimed.
