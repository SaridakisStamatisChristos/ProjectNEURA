# NEURA v4 • Fast reconstruction pilot

All five pairs cleared all four exploratory screens frozen at 28cb13c. The scoring implementation and weight hashes were locked at c609247 before unseen evaluation. The result supports useful, partly editable signals on a structured reconstruction problem. It does not establish language or grammar.

| Measure | Result | Comparison |
|---|---:|---:|
| Familiar property accuracy | 82.43% | 12.65% shuffled |
| Unseen property accuracy | 81.92% | 12.55% shuffled |
| All four unseen properties correct | 36.68% | 2.13% nearest familiar replay |
| Selective symbol edits | 39.68% | 1.86% random |
| Fresh listener unseen property accuracy after 10k trials | 80.21% | 12.97% reassigned |

Exact familiar accuracy was 38.27%. Across 5,120 held-out cases, all four properties were correct 1,878 times. Individual pair exact rates ranged from 29.79% to 44.14%. Nearest replay is a specific weak baseline with ties resolved by index. The stronger v3 comparisons remain separate.

In C, first choose a desired change to one predicted property. A rule fitted only on familiar examples chooses one position and symbol per requested property and value. Success requires the new value and preservation of the other three predictions. Prior errors can be preserved. Requiring a completely correct original as well gives 16.24% across all attempts. In D the new listeners began at 12.45% property accuracy. Only the listener learns. After practice exact accuracy was 33.34%. Reassignment breaks the training association with the original code, so this control cannot establish a learning speed advantage over arbitrary stable codes.

Exploratory audit after scoring. Among 1,200 held-out cases with packets absent from the familiar greedy table, 896 were exactly correct. Only 22 cases used packets absent from all sampled training traffic, and 19 of those were correct. Most messages had appeared during exploration. Distinguish new objects from entirely new signals.

The task supplies separate property inputs and outputs, additive logits and partial credit. No particular symbol is assigned to any property. Both learners run in one process with distinct parameters and random streams. This differs substantially from v3 image selection. Results are descriptive across five pairs. Training used 500,000 joint decisions plus 100,000 listener adaptation decisions. No larger sweep was launched.

## Replay

From this directory use Python 3.12.16 and NumPy 2.3.5 with one BLAS thread. Keep the sibling NEURA_Y/roles.py. Run python pilot.py, python measure.py and python audit.py in order. With archived data the scripts compare arrays to the saved copies. Other numerical environments can diverge during optimization. The archive stores targets, four message symbols, four motor decisions and number correct per interaction, plus policy weights and evaluation arrays. The SHA-256 lock applies to the original five training files.

[Matched comparison of property banks, synthetic text and images](INPUTS.md)

[30-pair reward comparison and listener crossover](REWARD-RESULTS.md)

### CPU replay note

The original v4 evidence uses the SkylakeX OpenBLAS kernel. Set OPENBLAS_CORETYPE=SkylakeX on compatible AVX-512 machines before retraining. A different CPU kernel changed floating-point rounding and sampled training trajectories in CI. The Haswell reference in haswell.json records a separate rerun of the pilot and first matched seed. It is excluded from all primary statistics. CI always checks the full paired analysis and Haswell fixture, and also checks the original training fixture on AVX-512 runners.

[Human-written English source identification pilot](NATURAL.md)

[Same-book continuation selection](CONTINUATION.md)

[Sequential memory and scrambled word order](SEQUENCE.md)

[Same-word role reversals and single-noun controls](REVERSAL.md)

[Persistent 16-agent society and communication tests](SOCIETY.md)
