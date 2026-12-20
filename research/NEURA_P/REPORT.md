# Campaign P — bounded vocabulary evolution

[Protocol](PROTOCOL.md) frozen at 80dfb8235a085a6ef649e701d886b09aa48f1251. [Implementation](https://github.com/SaridakisStamatisChristos/ProjectNEURA/commit/bf11fc546fbaf0d33ce191bf89c019eeded2674f). Five pilots per gate followed by twenty locked confirmations per gate. No tuning or exclusions. The same seeds span gates. The 150 records represent 25 lineages. This study concerns a finite vocabulary with engineered allocation rules.

| Gate | Confirmation comparison | Mean paired effect and 95% interval | Finding |
|---|---|---|---|
| P0 | Two six-stage schedules per seed | 50 streams including pilots | Integrity checks passed |
| P1 | Adaptive vs random utility | +0.15179 [0.11225, 0.19192] | Supported |
| P2 | Four rehearsed vs none, phase 4 first-four accuracy | 0 pp [0, 0] | Unsupported |
| P3 | Structured vs lookup on withheld combinations | +62.50 pp [56.25, 68.75] | Supported under prescribed slot alignment |
| P4 | Reward-only vs frozen visitor decoding at round 4 | +86.25 pp [78.75, 93.75] | Supported in finite permutation game |
| P5 | Adaptive eight vs fixed four, uniform active accuracy | +42.66 pp [39.69, 45.94] | Supported for these unequal capacities |

Paired percentile bootstrap, 10,000 resamples. Holm-adjusted one-sided sign test p = 0.0000047684 for P1, P3, P4 and P5. P2 had 20 ties and p = 1. See [tests](results/tests.json), [seed hashes and differences](results/lineage.json), [confirmation means](results/means.json) and [trace format](TRACE.md).

## What the experiments establish

* P0. Instance tags are unique across splits within each stream. Object identities deliberately recur. The allocator sees a scrambled stable ID and ignores the nuisance tag. Receiver prediction takes a token only. Teaching conveys the target explicitly. A constant receiver gets 1/n on n uniformly weighted active types. This is a dictionary benchmark with known object boundaries.
* P1. The unused-first allocator expanded to 16 occupied slots. Active accuracy averaged 100% vs 83.85% random, 83.23% fixed 16, 50.21% fixed four and 100% identity. Mean active entropy was 2.667 bits for adaptive and 2.331 for random, with four physical bits per forward message. Deterministic messages give exact mutual information equal to entropy on each uniform active set. The win reflects collision avoidance. A fixed bijection also solves this task.
* P2. First-four accuracy by phase was 100, 100, 0, 0, 100, 100 percent for all three schedules. Rehearsal increased teaching cost from 320 to 400 or 480 bits per stream. Eight fresh distinct objects after rehearsal can evict every rehearsed item under least-recently-used replacement. Reintroduction restores accuracy by teaching again. This result is specific to timing and capacity.
* P3. Every primitive value occurs in final training. On withheld pairs, exact accuracy was 62.5%, attribute accuracy 81.25%, oracle 100%, shuffled 6.25%, cyclic substitution 3.75% and lookup 0%. All held slot tokens occurred in training, while 38.75% of whole messages had occurred. Mean 1.65 excess inputs per 16 over unique messages. Fourth-value accuracy increased from 0 to 76.43% after exposure including newly trained pairs. The learner receives a component-aligned architecture and supervised objective. Lookup always defaults to a seen pair. Neither the comparison nor the cross-task difference from O+ establishes spontaneous grammar.
* P4. A frozen visitor sent arbitrary symbols to a separately spawned receiver. Eliminating failed guesses using scalar feedback reached 43.75%, 76.25%, 100%, 100% across rounds, with a mean first perfect round of 2.75 and 80 training bits. Frozen stayed at 13.75%. Paired and supervised reached 100% after round one at 112 total training bits. Visiting adaptation reduced unaided home performance to 13.75%. Explicitly restoring the home inverse scored 100% by construction. The protocol is a bounded response and feedback exchange with a fixed sender. It does not show two-sided language invention.
* P5. Adaptive scored 91.67% vs 49.01% fixed over phases. At 16 active types the adaptive arm reached the uniform 8/16 ceiling and 58.59% on frequency-weighted probes. It recovered to 100% when four remained. Both arms use four wire bits, but addressable inventories differ. P1 provides the capacity-matched comparison.

## Reproducibility

Python 3.12.16, NumPy 2.3.5, CPU. Scalar replay checked retained records and six injected corruptions were rejected. A full local rerun matched the aggregate evidence and seed contrasts. [Scoped CI](https://github.com/SaridakisStamatisChristos/ProjectNEURA/actions/runs/50655852455) runs the same clean qualification. P3 raw parameter hashes are local provenance because floating point implementations can differ. This is internal verification. Independent external qualification remains open.
