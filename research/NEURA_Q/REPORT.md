# Campaign Q — convention transmission in twelve-agent populations

[Preregistration](PROTOCOL.md) 006907b45e76dacc6ed4e7c076fe7dacb682418c. [Source](https://github.com/SaridakisStamatisChristos/ProjectNEURA/commit/b9647e2b847dea866388f5c62f8efe1131a033cc) and [qualification run](https://github.com/SaridakisStamatisChristos/ProjectNEURA/actions/runs/50656530069). Five descriptive pilots and twenty locked confirmation seeds. All retained. The 31 conditions per seed share lineages and some controls deliberately repeat. 775 population runs, 1,488,000 interaction records excluding scheduler checks, 6,200 frozen matrices. Twenty paired confirmation units per primary comparison.

## Primary results

Effects in percentage points with paired 95% percentile bootstrap intervals. Holm correction over five one-sided exact sign tests. Support requires adjusted p at most .05, lower interval above zero and mean improvement of at least five points.

| Gate | Comparison | Effect [interval] | Adjusted p | Interpretation |
|---|---|---|---|---|
| Q0 | Scheduler, turnover, channel and state checks | 25 seeds × 5 topologies | — | Verified |
| Q1 | Complete minus ring | 0 [0, 0] | 1 | No final advantage |
| Q2 | Mixed minus scalar feedback | +4.64 [1.84, 7.80] | .00664 | Missed minimum effect |
| Q3 | Reconnected with teaching minus frozen, between groups | +65.83 [52.50, 77.92] | .0000153 | Supported |
| Q4 | Homogeneous minus heterogeneous, minority listeners | −6.48 [−13.83, −0.08] | 1 | Predicted disadvantage unsupported |
| Q5 | Paired teaching minus random wire | +66.82 [57.42, 74.56] | .00000477 | Supported |

[Tests](results/tests.json) · [Per-seed contrasts and observer hashes](results/lineage.json) · [Stage summaries](results/means.json)

## Interpretation

1. All four connected graphs reached 100% final cross-play with paired imitation. Mean first stage above or equal to 90% was 1.80 complete, 2.20 ring, 2.10 clustered and 2.25 small-world. The ring had 108 ordered non-neighbor pairs per population. All senders acted 40 times each stage. Mean final-stage minimum and maximum receiver counts ranged from 20.8 to 60.7 on the small-world graph. Equal sender counts do not guarantee equal exposure.
2. With three replacements per transition, final accuracy was 91.04% paired, 31.46% mixed, 26.82% reward-only, 26.65% shuffled and 24.92% frozen. Paired newcomers improved from 22.12% to 89.32% during the last stage. Turnover initially cost the paired population 29.36 points. Among survivors 50.14% of assignments changed relative to the preceding stage end. The strict learner swaps randomly after failure. Unlike P4, its partners also change and it has no persistent elimination list. This comparison cannot attribute the difference from P4 to population size alone.
3. Two isolated six-agent cliques achieved 100% within and 32.50% across after two stages. The complete-graph control reached 95.25% globally by then. Frozen reconnection and continued isolation stayed at 32.50% across. Teaching raised it to 92.26% after 480 contact events and 98.33% after 960, with 36.25% assignment drift. Contact included both within and between interactions. Teaching cost 5,760 logical bits over these two stages, frozen contact 3,840. A second schedule gave 100% across with teaching and 26.48% with shuffled contact. This is finite code alignment under explicit feedback.
4. Common-task minority accuracy was 92.08% in homogeneous populations and 98.56% with minority count memory, weighting and speaker skew. Memory alone and weighted memory reached 100%. The mean of population minima was 83.86% homogeneous and 95.68% fully heterogeneous. The mean number of agents below 50% was 0.50 and 0 respectively. Three fixed slots define the minority. Incentive is a weighted evidence update. No general benefit of heterogeneity follows.
5. Under new schedule seeds and label permutations, final paired scores with one, three and four replacements were 94.89%, 92.42% and 82.05%. Random tokens at three replacements yielded 25.61%. Clustered final accuracy fell to 90.83% with the new schedules. Label-equivariance checks passed on the matched complete graph. These are bounded robustness tests.

## Reproduction and record layout

CPU Python 3.12.16 and NumPy 2.3.5. Run `bash replay.sh` here for a clean comparison. To persist records run `python run.py fresh`, `python run.py fresh --verify`, then `python audit.py fresh`. Six injected trace corruptions must be rejected. Local replay matched all decompressed hashes and summaries. This is internal verification.

Q0 files contain graph, partition and [sender, listener, referent] schedules. Other Q{gate}-{seed}.gz files contain JSON indexed by arm, stage and monotonic event index. Plan = topology, mode, replacements, minority architecture. Stage born slots reset their generation. All stage-zero slots are new. Before and after arrays retain each object's token by slot. Ordered events contain sender, listener, private referent, sent token, received token, guess, feedback. Differences between tokens encode corruption. The response is an environment action. Feedback is a scalar bit in strict mode and odd zero-based mixed rounds, null in frozen play, a two-bit referent otherwise. Fixed widths, no EOS, variable headers or timing inputs. Training bits per stage are 1,920 frozen, 2,400 strict, 2,640 mixed and 2,880 paired. Frozen evaluations enumerate policies offline and reveal nothing to learners. A hypothetical live census would require 528 token and guess pairs. All codes are permutations with exactly two bits of entropy under uniform sampling, including uncoordinated populations.

Q5 uses seed + 100000. Agent seeds are 1000 times effective seed plus 100 times birth stage plus slot. Population RNG streams use 10000 times effective seed plus graph 1, labels 2, turnover 3, stage schedules 10–13 plus 10 times stage, noise 100 plus stage. Q2 strict uses twelve spawned workers reset between lineages. Only observation, symbol, scalar feedback and administrative reset or read-only observer queries pass through synchronous pipes. No timing features. Other conditions use separate in-process states. Spawn is an experimental boundary, not a sandbox.

Per-seed JSON files include all matrices (diagonal self-play excluded from means), per-agent scores, exposure counts and phase statistics. Never-met pairs exclude contact in either direction since either slot was replaced. Null conditional metrics are omitted from averages. Convergence value 5 is right-censored. All test referents recur in training. The four-object bijection and reversal rules are imposed. These experiments establish neither spontaneous grammar nor general machine culture.
