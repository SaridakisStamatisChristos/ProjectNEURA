# V4 • Withholding wrong choices during training

Thirty paired lineages. All three conditions used 40 candidates and the same reward. Exposed listeners saw withheld objects as wrong choices. Hidden listeners saw only the 40 familiar objects, and regular hidden also used noncyclic holdout graphs. All were evaluated on the same sampling rule. The 50k checkpoint is a prefix of each 200k run.

| Training | Condition | Familiar | Held out | Held out shuffled | Held out constant | Held out inverted texture |
|---|---|---:|---:|---:|---:|---:|
| 50k | Exposed | 62.01% | 3.84% | 0.44% | 0.60% | 13.10% |
| 50k | Hidden | 49.22% | 12.44% | 1.56% | 1.00% | 12.77% |
| 50k | Regular hidden | 47.45% | 12.05% | 1.53% | 1.40% | 10.19% |
| 200k | Exposed | 68.15% | 4.41% | 0.42% | 0.50% | 16.17% |
| 200k | Hidden | 53.25% | 14.01% | 1.77% | 0.78% | 14.09% |
| 200k | Regular hidden | 51.10% | 12.44% | 1.66% | 1.55% | 12.42% |

At the pilot budget the mean gain was 8.60 percentage points (95% paired bootstrap 6.78–10.40, 29/30 positive, adjusted p = 2.89e-8). At 200k it was 9.60 points (8.07–11.10, 30/30 positive, adjusted p = 1.86e-9). Both fell below the preregistered 10-point mean cutoff. The direction replicated and persisted. Neither passed all criteria. Familiar accuracy fell 14.90 points at 200k. Hiding objects changes the mix of familiar distractors too. This limits causal attribution.

Lighting and reversed order left aggregate accuracy unchanged, as expected from the supplied image normalization and candidate scorer. Texture inversion is a stress test with possible aliases. The shifts in accuracy show that this input transformation matters. No compositionality claim.

All 18 million training rewards were reconstructed. Both checkpoints passed inventory and independent decision checks. One matched 50k pair was rerun through the original pilot loop and reproduced every array. No exclusions. Use bash confirm/replay.sh from research/NEURA_U, then python confirm/prefix.py for the prefix comparison. The raw bundle supports evaluation replay. A clean checkout retrains, which may diverge on different numerical stacks. Per-lineage scores and paired statistics are in data/rows.json and data/summary.json.
