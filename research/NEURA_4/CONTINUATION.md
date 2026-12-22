# Four-choice English continuation pilot

Use the [eight source texts and trimming rule](NATURAL.md) from the source identification pilot. Split each book at 75% before making disjoint 64-token passages. Split each passage into 32 opening tokens and the actual next 32. No book identity or passage index is supplied to either agent.

Train ten fresh pairs (40501–40510) for 32,000 decisions each. The sender sees only the opening and emits four eight-way symbols. The listener uses them to rank four endings from the same book, sampled without replacement. Both get a binary reward. Use normalized word counts with training-only inverse document frequency and the top 1,024 training words. Word order inside each half is lost.

Primary outcome is mean accuracy on held-out, randomly grouped quartets. Each ending is correct once for the four openings sharing the same choices. Average over 16 fixed groupings and weight books equally. Compare with the exact average over all message shuffles within each quartet (25% by balance) and direct cosine matching with unrestricted access to the opening. Also measure training accuracy and report per-book results. Repeated groupings and seeds reuse passages. This tests local continuity cues, with no claim about syntax or story comprehension.

## Results

Across 320,000 training decisions, ten pairs learned on 9,072 passages and were evaluated on the same 3,012 held-out passages. Each listener received only a message and the four endings. Each book contributed equally to the mean.

| Method | Held-out accuracy |
|---|---:|
| All 24 message permutations averaged per quartet | 25.00% |
| Learned four-symbol messages | 31.79% |
| Direct TF-IDF cosine similarity | 47.13% |

All ten pairs exceeded chance (30.69–32.83%). The gain was 6.79 percentage points. Training accuracy was 46.08%. The listener benefited from communication, but direct lexical matching performed better. The direct method sees the full opening vector, so this comparison does not isolate the cost of the channel. The task is retrieval of an adjacent block of text. Repeated names and topic words could suffice.

Each batch draws one quartet per book. All four openings share the same four endings and the listener scores each candidate separately with the same weights and no position input. Token counts are weighted by one plus the natural log of the ratio of smoothed training half-passage count to smoothed document frequency. Inputs have norm two. Each log row stores passage index, four symbols, choice and binary reward. Groups of four consecutive rows give the candidate indices in order. Book boundaries are recorded in the counts file. The archive includes the count matrices and vocabulary for replay.

## Reproduce

Use Python 3.12.16 and NumPy 2.3.5 from research/NEURA_4 with the sibling NEURA_Y/roles.py. To regenerate features use the numbered files linked in NATURAL.md. Full retraining can diverge on different BLAS kernels. Use a clean copy without continuation_data or continuation.json for a new numerical run.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python continuation.py --replay
python check_continuation.py
python continuation.py --prepare /path/to/numbered/files
```

[Seed and book results](continuation.json) · [Experiment](continuation.py) · [Independent score check](check_continuation.py)
