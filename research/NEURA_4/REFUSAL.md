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
