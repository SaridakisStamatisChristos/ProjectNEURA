# Can the four symbols distinguish reversed roles?

Use controlled English sentences with 16 nouns and five verbs. Each pair has identical words in opposite roles, such as “the dog chased the cat” and “the cat chased the dog”. The sender sees one sentence. The listener gets only the four symbols and both alternatives, scored independently. Both directions are equally frequent in evaluation and both candidate orders are checked.

First test the ten frozen [novel continuation models](SEQUENCE.md) on the four verbs in their vocabulary, without updates. Then train ten fresh recurrent pairs (40601–40610) on active sentences for 32,000 decisions each with binary reward. Hold out both directions of every noun pair at distance one or two on a randomly permuted 16-noun circle per seed, across all verbs. Every noun remains familiar in both roles.

Primary measure is accuracy on unseen noun pairs. Report the proportion of pairs with both directions correct, and compare with removing order and averaging over intact and exchanged packets. Probe the sender with either noun hidden and with the equivalent passive (“the cat was chased by the dog”) while keeping listener choices active. Passive sentences are unseen in task training. A first- or last-noun code can solve the active task perfectly, so success there alone cannot establish grammatical roles.

## Results

The ten frozen agents trained on novels scored 49.89% across all 120 noun pairs, four verbs and both directions. The original vocabulary lacks “chased”. This transfer check changes the task from continuation retrieval to sentence matching.

Ten new pairs trained from scratch made 320,000 decisions. Each seed reserved 32 noun pairs across all five verbs, giving 320 held-out sentences. The resulting 3,200 evaluations reuse vocabulary and templates.

| Condition | Accuracy |
|---|---:|
| Familiar active sentences | 92.45% |
| Unseen pairs, active | 88.22% |
| First noun hidden from sender | 89.16% |
| Last noun hidden from sender | 47.47% |
| Passive input, active choices | 11.69% |
| Sender words sorted | 50.00% |
| Random permutation of messages within a pair, exact average | 50.00% |

All ten runs beat chance on unseen active sentences (62.19–97.19%). Both directions were correct for 76.50% of held-out pair and verb combinations. A simple rule that communicates the last noun and selects the active sentence ending in that noun scores 100% on active and 0% on passive. The learned behavior follows this pattern closely. It provides evidence of position-sensitive signaling. It cannot establish grammatical understanding or an invented grammar. The passive probe changes length and introduces unfamiliar function words as well as flipping noun order.

## Method and replay

Fresh models use the same recurrent equations as the [sequential memory pilot](SEQUENCE.md), with uniform word weights before normalization and zero-weight left padding. The sender reads left to right and the listener reads alternatives backward. For masking, the hidden noun contributes zero at its original time step. Both directions share the same two independent candidate scores per message, with ties worth half credit. Neither agent sees a target index. Each log row stores sentence index, four symbols, choice and binary reward. Even and odd sentence indices encode opposite directions.

Run in research/NEURA_4 with Python 3.12.16, NumPy 2.3.5 and sibling NEURA_Y/roles.py. The archive includes the frozen weights and vocabulary inputs needed for replay. Training can diverge across numerical environments.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python reversal.py --replay
python check_reversal.py
python reversal.py
```

[Results per seed](reversal.json) · [Experiment](reversal.py) · [Checks](check_reversal.py)
