# NEURA v4 • Refused, or never heard?

## Protocol, fixed before any run

In [reciprocity](RECIPROCITY.md) an unanswered request was recorded as a negative outcome even when it lost an inbox tie and the peer never saw it. One signed input also forced help and nonresponse to have opposite effects. This experiment separates the two issues in a 2 x 2 design.

| Arm | History input | Requests the peer could not answer |
|---|---|---|
| signed-merged | One signed value (the original delayed arm) | Recorded as a miss |
| signed-aware | One signed value | Leave the record unchanged |
| split-merged | Separate help and miss values | Recorded as a miss |
| split-aware | Separate help and miss values | Leave the record unchanged |

A request could be answered if it won the inbox before tick 3. If so, anything other than a nonempty reply is a miss. The aware arms assume the environment tells a sender whether its request could be answered. Everything else, including random streams, costs, own-harvest rewards and delayed credit, follows the original delayed arm. Split arms have twice as many history coefficients.

Twelve populations: the recorded seeds 40701-40703 plus new seeds 40704-40712, each trained through all earlier stages with the unchanged code. Every arm trains 8,000 days, then runs 1,200 evaluation days per condition. The population is the unit of analysis.

Primary comparisons, two-sided exact sign-flip tests with Holm correction over the two:

1. Net payoff of split-aware minus signed-merged.
2. Net payoff of split-aware minus its own silent control.

Secondary and descriptive: both factor main effects on net payoff and reply choice, and the controlled probability of replying after a last outcome of help, neutral or miss. In split arms, compare help with neutral and miss with neutral separately.

Validity check: signed-merged on seeds 40701-40703 must reproduce the recorded delayed-arm weights exactly. No arm, seed or metric will be dropped after results are seen.

## Results

**With separate inputs, agents withheld replies after a miss but did not reward help.** Separating refusals from unanswerable requests did not make communication pay. The signed-merged arm reproduced the recorded delayed-arm weights exactly on all three original seeds.

| Primary comparison, net payoff per agent-day | Mean | 95% interval | Populations positive | Holm p |
|---|---:|---:|---:|---:|
| split-aware minus signed-merged | -0.0030 | -0.0098 to +0.0038 | 4 of 12 | 0.341 |
| split-aware minus silence | -0.0192 | -0.0246 to -0.0138 | 0 of 12 | 0.001 |

| Arm | Reply after help | Neutral | After miss | Help minus neutral | Miss minus neutral | Net | Net under silence |
|---|---:|---:|---:|---:|---:|---:|---:|
| signed-merged | 22.26% | 16.08% | 12.10% | +6.18 pp | -3.98 pp | 0.4758 | 0.4927 |
| signed-aware | 21.56% | 17.26% | 14.74% | +4.31 pp | -2.52 pp | 0.4787 | 0.4924 |
| split-merged | 13.93% | 14.52% | 10.18% | -0.60 pp | -4.35 pp | 0.4714 | 0.4917 |
| split-aware | 15.34% | 15.93% | 11.59% | -0.59 pp | -4.34 pp | 0.4727 | 0.4919 |

In both signed arms the help effect was positive in 12 of 12 populations. In both split arms it was slightly negative on average and positive in 2 of 12. The miss effect was negative in every population and arm. The apparent reward for help in the earlier experiment therefore depended on the signed input, which made any learned penalty for misses also act as a bonus for help.

About 30% of unanswered requests could not have been answered. Leaving them out of the record changed net payoff by +0.0021 (interval -0.0015 to +0.0058, unadjusted p 0.23) and the reply rate by +1.8 points (p 0.13). Separate inputs lowered net payoff by 0.0052 (unadjusted p 0.026). No arm beat silence in any population.

## Limits

Secondary p values are unadjusted and exploratory. The probe changes one remembered outcome in a fixed policy. Intervals are t intervals over 12 populations. Three of them motivated this experiment; the nine new populations show the same pattern. Split arms learn four history coefficients instead of two, so they also differ in capacity and effective learning speed. Populations inherit reply habits that were already declining. The result covers this environment, cost and training length. It does not show that reciprocity cannot emerge.

## Reproduce

Use Python 3.12 and NumPy 2.3.5. The recorded run used Python 3.12.3 with OPENBLAS_CORETYPE=SkylakeX. In an empty directory run the two scripts in order. Missing earlier stages are trained automatically.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python /path/to/NEURA_4/refusal.py
python /path/to/NEURA_4/check_refusal.py
```

The checker rebuilds every private record from logged events, replays every evaluation and writes [refusal.json](refusal.json). Trajectories and weights are regenerated, not stored in Git.
