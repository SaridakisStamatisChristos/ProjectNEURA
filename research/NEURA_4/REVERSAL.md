# Can the four symbols distinguish reversed roles?

Use controlled English sentences with 16 nouns and five verbs. Each pair has identical words in opposite roles, such as “the dog chased the cat” and “the cat chased the dog”. The sender sees one sentence. The listener gets only the four symbols and both alternatives, scored independently. Both directions are equally frequent in evaluation and both candidate orders are checked.

First test the ten frozen [novel continuation models](SEQUENCE.md) on the four verbs in their vocabulary, without updates. Then train ten fresh recurrent pairs (40601–40610) on active sentences for 32,000 decisions each with binary reward. Hold out both directions of every noun pair at distance one or two on a randomly permuted 16-noun circle per seed, across all verbs. Every noun remains familiar in both roles.

Primary measure is accuracy on unseen noun pairs. Report the proportion of pairs with both directions correct, and compare with removing order and averaging over intact and exchanged packets. Probe the sender with either noun hidden and with the equivalent passive (“the cat was chased by the dog”) while keeping listener choices active. Passive sentences are unseen in task training. A first- or last-noun code can solve the active task perfectly, so success there alone cannot establish grammatical roles.
