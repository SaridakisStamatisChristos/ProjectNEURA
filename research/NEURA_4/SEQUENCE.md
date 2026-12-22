# Does word order help continuation selection?

Keep the [continuation pilot](CONTINUATION.md) split, word vocabulary, four symbols, same-book alternatives, 16 test groupings and 32,000 decisions per pair. Repeat seeds 40501–40510 to match the archived word-count runs. Initialize two fresh pairs per seed identically. Train and test one on original text and the other on independent fixed permutations within each 32-token half, preserving counts. Use a different permutation draw for each seed.

Both agents learn 32 independent recurrent traces. A trace retains a learned fraction of its previous state and adds the current word's learned contribution. Scan openings forward and candidate endings backward so both finish at the boundary. Reset between halves. The listener sums the traces selected by the four symbols. Equal retention of one recovers the word-count model.

Primary comparison is original minus scrambled accuracy on unseen passages with books weighted equally. Report a paired 95% bootstrap interval over ten seeds, wins and comparison to the archived word-count model. Also scramble only at test time for the original-trained agents. This tests position and proximity to the boundary. Even a gain would not establish grammar.

## Results

Ten matched runs per arm used 640,000 training decisions in total. The 9,072 training passages and 3,012 held-out passages match the continuation pilot.

| Training and evaluation | Held-out accuracy |
|---|---:|
| Original order throughout | 32.77% |
| Scrambled throughout | 32.18% |
| Original training, scrambled evaluation | 32.61% |
| Archived word counts | 31.79% |
| Chance | 25.00% |

Original order won 8 of 10 paired runs against scrambled training and evaluation. The mean advantage was 0.59 percentage points (95% paired seed interval 0.18 to 1.05). Shuffling only at evaluation cost 0.16 points (−0.04 to 0.37), leaving little evidence that these trained agents require original order at inference.

Across 320 traces per role in the ordered arm, the median remaining weight after 31 steps was 79.6% for senders and 74.1% for listeners. The memory retained most of the earliest contribution. This is a small training advantage on these eight books. The model can weight words by position but cannot distinguish grammatical relations independently of word and position cues. A more discriminating follow-up would require choosing between endings with identical words and different order.

## Implementation

Each agent starts with 32 retention parameters set to −3.5 in log decay-rate units. Retention is exp(−exp(parameter)). At each word the state is multiplied by retention and the learned word vector is added, scaled by inverse document frequency and the original normalization for that half. Out-of-vocabulary words advance time with zero input. The implementation uses the equivalent powers of retention for speed. Each agent updates its embeddings and retention independently from the shared binary reward. The parameters allow sensitivity to position but there are no nonlinear interactions between successive words.

The two new arms share the same starting weights, sampling streams and batches within each pair. The archived count comparison shares initial word weights and batches but initializing the memory parameters advances the random streams. Its comparison is secondary. We resample paired seed differences 20,000 times for percentile intervals. These quantify run variability on the same passages and books.

## Replay

From research/NEURA_4 use Python 3.12.16 and NumPy 2.3.5 with sibling NEURA_Y/roles.py. The archive stores token indices (1024 marks unknown words), training logs in the [previous format](CONTINUATION.md), and final weights and log decay rates. It includes the earlier count matrix to verify the split and vocabulary. The optional preparation step uses the numbered [novel files](NATURAL.md). For retraining on different BLAS kernels keep a separate copy without sequence.json and the individual seed files because training can diverge.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python sequence.py --replay
python check_sequence.py
python sequence.py                 # retrain using token indices
python sequence.py --prepare /path/to/numbered/files --replay
```

[Seed results](sequence.json) · [Experiment](sequence.py) · [Checks](check_sequence.py)
