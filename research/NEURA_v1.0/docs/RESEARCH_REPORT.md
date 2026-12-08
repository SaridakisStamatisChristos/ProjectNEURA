# NEURA v1.0 — empirical research report

## Executive finding
Three scalar-reward training runs (seeds 71, 113, 127) independently learned an exact three-slot compositional code: each slot is a bijection for one distinct attribute; all 64 states reconstructed correctly, including all 16 held-out states. The lexicon is inferred exclusively from training examples and then independently validated on the entire finite grid. This is a genuine bounded compositional code, not a full language or a claim that emergence is inevitable.

## Main results (mean ± sample SD across seeds; accuracy in percent)

| Condition | n | Seen | Held-out | Full-grid | H(M) bits | Topographic similarity |
|---|---:|---:|---:|---:|---:|---:|
| A | 5 | 100.00% ± 0.00 | — | 100.00% ± 0.00 | 2.000 | — |
| A_reward | 5 | 90.00% ± 13.69 | — | 90.00% ± 13.69 | 1.800 | — |
| B | 5 | 96.25% ± 5.59 | — | 96.25% ± 5.59 | 3.925 | 0.831 |
| C | 5 | 82.92% ± 1.74 | 28.75% ± 12.96 | 69.38% ± 3.60 | 5.426 | 0.692 |
| D2 | 5 | 30.42% ± 1.86 | 2.50% ± 3.42 | 23.44% ± 1.56 | 3.854 | 0.536 |
| D1 | 5 | 7.92% ± 0.93 | 1.25% ± 2.80 | 6.25% ± 0.00 | 1.981 | 0.354 |
| D4 | 5 | 99.58% ± 0.93 | 58.75% ± 26.00 | 89.38% ± 6.76 | 5.873 | 0.674 |
| G_quant | 5 | 74.17% ± 24.19 | 63.75% ± 37.86 | 71.56% ± 27.59 | 5.525 | 0.670 |
| G_float | 5 | 100.00% ± 0.00 | 100.00% ± 0.00 | 100.00% ± 0.00 | 6.000 | 0.492 |
| C_opaque | 5 | 77.92% ± 3.49 | 2.50% ± 3.42 | 59.06% ± 2.04 | 4.715 | 0.272 |
| C_reward | 5 | 68.75% ± 22.00 | 58.75% ± 34.40 | 66.25% ± 24.87 | 5.313 | 0.748 |
| D_anneal3 | 5 | 87.08% ± 5.97 | 13.75% ± 12.81 | 68.75% ± 6.54 | 5.413 | 0.629 |
| D_anneal2 | 5 | 32.08% ± 1.14 | 1.25% ± 2.80 | 24.38% ± 0.86 | 3.842 | 0.532 |
| D_anneal1 | 5 | 7.92% ± 0.93 | 1.25% ± 2.80 | 6.25% ± 0.00 | 1.964 | 0.379 |
| C_reward_rep | 10 | 71.25% ± 17.15 | 47.50% ± 30.93 | 65.31% ± 20.44 | 5.313 | 0.730 |
| C_reward_random | 5 | 61.25% ± 6.69 | 11.25% ± 10.27 | 48.75% ± 6.85 | 4.949 | 0.559 |

A/B have no held-out cases; their topographic similarity may be undefined. Main segments: 85, of which 15 warm-start stages share earlier weights. Pilot: 50 archived separately, not additional independent evidence. Each main segment used 450×64 training messages.

## Factorization and specimen
The exact reward-only factorizations were observed in 1/5 initial modular runs and 2/10 post-discovery modular replications (3/15 total). None of five random-heldout runs was perfect; their mean held-out accuracy was 11.25%. These are descriptive small-sample frequencies and do not establish population rates or statistical significance.

### Seed 71 — inferred dictionary
Symbols S0–S3 have context-dependent meanings according to slot, not one global token meaning. Attributes are abstract indexed values A, B and C. The observer fits the mapping from seen states alone.

| Slot | Attribute | S0 | S1 | S2 | S3 |
|---:|---|---:|---:|---:|---:|
| 1 | B | 2 | 3 | 1 | 0 |
| 2 | C | 1 | 3 | 2 | 0 |
| 3 | A | 3 | 2 | 0 | 1 |

The bounded provisional structure is [encode(B), encode(C), encode(A)]; no symbol ordering was assigned to specific attributes. This is a fixed-slot compositional code, not a learned general syntax. The environment supplied the slot count and factored input/output structure.

| Unseen state (A,B,C) | Raw message | Beta reconstruction |
|---|---|---|
| (0, 0, 0) | S3 S3 S2 | (0, 0, 0) |
| (0, 1, 3) | S2 S1 S2 | (0, 1, 3) |
| (0, 2, 2) | S0 S2 S2 | (0, 2, 2) |
| (0, 3, 1) | S1 S0 S2 | (0, 3, 1) |
| (1, 0, 3) | S3 S1 S3 | (1, 0, 3) |
| (1, 1, 2) | S2 S2 S3 | (1, 1, 2) |
| (1, 2, 1) | S0 S0 S3 | (1, 2, 1) |
| (1, 3, 0) | S1 S3 S3 | (1, 3, 0) |
| (2, 0, 2) | S3 S2 S1 | (2, 0, 2) |
| (2, 1, 1) | S2 S0 S1 | (2, 1, 1) |
| (2, 2, 0) | S0 S3 S1 | (2, 2, 0) |
| (2, 3, 3) | S1 S1 S1 | (2, 3, 3) |
| (3, 0, 1) | S3 S0 S0 | (3, 0, 1) |
| (3, 1, 0) | S2 S3 S0 | (3, 1, 0) |
| (3, 2, 3) | S0 S1 S0 | (3, 2, 3) |
| (3, 3, 2) | S1 S2 S0 | (3, 3, 2) |

## Compression and information bound
For a uniform source with N states and at most M distinct messages, deterministic decoding can correctly identify at most one state per message, so accuracy ≤ min(1,M/N). The same bound holds for stochastic encoders/decoders: for each message m, sum_x P(m|x)P(decoder=x|m)≤1. Summing over messages and dividing by N proves the claim. With K=4 and N=64, the maximum exact accuracy is 6.25%, 25%, and 100% at 2, 4, and 6 nominal bits respectively. A fixed human-designed positional code attains the full-grid bound; the learned systems do not exceed it. This elementary result is not claimed novel. At six bits, observed C entropy/MI is 5.426 bits. The 4→3→2→1 warm-start path preserves high seen accuracy at L=3 (87.08%) but only 13.75% held-out accuracy. Compression did not reliably improve compositionality.

## Controls and transmission
For gradient C, full-grid exact accuracy 69.38% falls to 1.66% under random messages or message permutation, 1.56% constant channel, 16.25% reversal, 0% global cyclic symbol substitution, 20.10% mean single-slot zeroing, and 50.22% with 10% independent slot noise. The zeroing value is a legitimate symbol, not a special erasure; interpretation is limited accordingly.

Fresh reward-only Gamma on the original reward C languages: mean held-out accuracy 31.25%, 43.75%, 53.75% after training on 12, 24 and 48 seen states respectively. For perfect seed 71, Gamma reaches 81.25%, 100%, 100% held-out; 73.44%, 98.44%, 100% full grid. The original gradient Gamma series is nonmonotone (40%, 36.25%, 33.75% held-out) and uses nonnested subsets. Cross-play between distinct initial reward-only seeds averages 1.5625% full-grid accuracy—chance, despite successful within-run codes. Conventions differ.

Novel direct predicate heads (five original reward C runs) achieve mean held-out accuracy 73.75% equality, 48.75% sum parity, 81.25% less-than; train-majority baselines 75%, 0%, 62.5%. Equality did not beat majority, parity baseline is artificially low because the modular split makes held-out sum even, and less-than improves descriptively. These are exploratory downstream-task results, not general intelligence.

## Continuous latent communication
Float vectors attain perfect reconstruction across five runs, but carry three float32 coordinates (96 nominal bits); entropy of distinct vectors is 6 bits on this finite source, not an actual channel rate. At matched six nominal bits, four-level scalar quantization achieves 63.75% held-out (large seed variability) versus 28.75% gradient discrete and 58.75% initial reward-only discrete. Architecture, optimization and noise models differ; no superiority claim.

## Campaign ledger

| Campaign | Status | Evidence / limit |
|---|---|---|
| A | Executed | Stable primitive mappings; reward-only fails to reach perfection in 2/5. |
| B | Executed, partial scope | Abstract factors, no actual grounded scenes or relationships. |
| C | Executed | Three exact bounded factorizations; many failures. |
| D | Executed | Fixed-rate sweep and warm-start pruning, no variable-length code. |
| E | Executed, partial scope | Order sensitivity and positional conventions; recursive grammar unverified. |
| F | Executed | Fresh Gamma with environmental feedback; cross-architecture transfer untested. |
| G | Executed | Real local continuous and quantized neural channels; no proprietary hidden states. |
| H | Executed | Train-only observer dictionary and raw specimens; bounded interpretations. |
| I | Executed, partial qualification | Interventions, alternate split, seed replication, independent metric/model replay; external training replication unverified. |

Independent evaluation: 8430 main + 320 extended = 8750 checks, 0 failures. Same-host distinct implementation, not external independent training.

## Negative results and decision
The dominant finding is conditional emergence. High familiar-state accuracy does not ensure systematicity. Opaque observations fail held-out generalization; 6-bit gradient codes underperform fixed encoding; compression can harm systematicity; random-split reward-only results are much weaker; arbitrary token conventions do not transfer zero-shot between independently trained populations; grammar beyond imposed fixed-length slots is not established. Continue J to test the causal role of factorized inputs, split structure, reward and architecture. No SOTA or scientific priority claim.
