# NEURA v4 • Does honesty survive costly, fallible checking?

## Protocol, fixed before the confirmatory run

In [the honesty experiment](HONESTY.md) remembering whether answers were true reduced lying, but checking was free and never wrong. Here it can be wrong, cost something and be skipped. All else follows that experiment, starting from random vocabularies with lying possible from the first day.

An agent that receives an answer may check it. A check compares the answer with the truth and records it as good or bad. An answer that is not checked is recorded as good. Never checking is therefore the same as *answered* memory, and free, certain checking the same as *verified* memory.

| Condition | Checking |
|---|---|
| answered | Impossible |
| error_0, error_0.05, error_0.1, error_0.2, error_0.4 | Free and automatic. The result is reversed with this probability. 0.5 would be pure noise |
| cost_0, cost_0.01, cost_0.03 | Always right but optional, at this price per check. A message costs 0.06 |

Optional checking is governed by five habits, a base rate and four weights on the partner record, copied and mutated like the others. Agents start by checking about 88% of answers.

24 new populations (70001-70024), nine conditions, fixed partners and random villagers, 150,000 days each with the second half analysed: 432 histories. The population is the unit, averaging the two partner settings.

Four primary comparisons, two-sided exact sign-flip tests with Holm correction:

1. Slope of the share of lies on the error rate, fitted within each population. Expected positive.
2. Share of answers checked, cost_0.03 minus cost_0. Expected negative.
3. Share of lies, cost_0.03 minus error_0. Expected positive.
4. Net payoff, cost_0.03 minus answered. No firm expectation: is costly checking worth having at all?

Secondary and unadjusted: every condition against answered on lies and net payoff, the payoff change of an agent that always lies, final states as in the honesty experiment, and *lapses*. A lapse is a history with a block of honest talk (replies above 50%, lies below 5%), then checking below 20%, then deceptive talk (replies above 50%, lies above 15%), in blocks of 7,500 days.

A sensitivity sweep missing from the honesty experiment is included. Message cost, copying rate, habit noise and learning rate are halved and doubled, comparing answered and verified memory on six further populations (70101-70106): 192 histories, descriptive only.

Pilots used seeds 9001-9003, which are excluded. They showed checking dying out and lies returning with fixed partners at cost 0.03, and very variable results among strangers. All 624 histories will be reported.
