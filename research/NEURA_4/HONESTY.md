# NEURA v4 • Does memory protect honesty?

## Protocol, fixed before the confirmatory run

In [the origin experiment](ORIGIN.md) agents could refuse to answer but could not answer falsely. Here an agent that answers can also name a wrong place, chosen at random from the other three, at the same cost as a true answer. Sites hold three agents, so misdirecting a rival who wants the same resource can leave room for oneself. Everything else follows the origin experiment.

Lying is governed by six further habits: log odds of lying to a rival, log odds of lying to anyone else, and four weights on the partner record. They are copied and mutated like the other habits. Whether the asker is a rival is judged from the understood request. Agents start mostly honest, with about 12% lies. No agent is told that it was lied to.

| Memory | What the partner record stores |
|---|---|
| none | Hidden |
| answered | Whether the partner last answered |
| verified | Whether the partner's answer turned out right for the asker. Honest mistakes count against the partner too |

Two starting points: *zero*, where language, habits and lying develop together from random vocabularies, and *established*, where 60,000 days without the option to lie come first. Both memory types also run with lying impossible from zero, as a reference. Fixed partners and random villagers are both used.

24 new populations (60001-60024), 16 histories each, 384 in total. Each runs 150,000 days with the second half analysed. The population is the unit, averaging partner settings and starting points.

Four primary comparisons, two-sided exact sign-flip tests with Holm correction:

1. Share of answers that are lies, verified minus answered.
2. Accuracy of uninformed agents after an answer, verified minus answered.
3. Net payoff, verified minus answered.
4. Under answered memory, share of lies to rivals minus share of lies to others.

Expected: lower, higher, higher, higher. Secondary and unadjusted: comparisons with none, with silence and with the no-lying references, payoff change when one agent per partner pool always refuses, always lies or never lies, and counts of populations that end speaking honestly (replies above 80%, lies below 5%, accuracy above 90%), speaking deceptively (replies above 80%, lies above 15%) or quiet (replies below 20%).

Pilots used seeds 9001 and 9002, which are excluded. Selective lying to rivals appeared under every memory type in some pilot histories, and one verified society drifted back into lying, so the outcome is not assured. A site capacity of two was also piloted and dropped because communication then earned no more than silence. All 384 histories will be reported.
