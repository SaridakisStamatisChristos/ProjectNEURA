# NEURA v4 • Who gains from checking the truth?

## Protocol, fixed before the confirmatory run

[Costly, fallible checking](CHECKING.md) left two questions open. The rise in lying was clear only with fixed partners, in a split made after the results were seen. And checking declined when it cost something, but whether societies would be better off keeping it was never tested.

This study uses fixed partners only and 48 new populations (80001-80048), twice as many as before. Rules, starting habits, run length and analysis window are unchanged. Two conditions are new: *compulsory* checking, where every answer is checked and paid for.

| Condition | Checking |
|---|---|
| answered | Impossible |
| error_0, 0.05, 0.1, 0.2, 0.4 | Free, automatic, reversed with this probability |
| optional_0.01, optional_0.03 | Always right, habit-governed, at this price |
| compulsory_0.01, compulsory_0.03 | Always right, automatic, at this price |

After each history, one agent in every pair is switched for 3,000 days while all habits stay frozen: to never checking where checking is automatic, and to always checking where it is optional. This measures the short-run effect on the agent and on its partner. The other agent of each pair is then switched instead and the two are averaged.

Four primary comparisons, two-sided sign-flip tests on 2,000,000 random sign draws with a fixed seed, Holm corrected:

1. Slope of the share of lies on the error rate. Expected positive.
2. Share of lies, optional_0.03 minus error_0. Expected positive.
3. Net payoff, compulsory_0.01 minus optional_0.01. Expected positive if checking is worth its price to society.
4. Own payoff change of an agent that stops checking under compulsory_0.01. Expected positive if individuals are tempted to stop.

If both 3 and 4 are positive, checking behaves as a public good: worth having, but individually tempting to skip. If 3 is not positive, that description is unsupported here. At price 0.03 earlier averages suggest compulsory checking may cost about as much as it earns, so it is secondary.

Secondary and unadjusted: the same comparisons at price 0.03, effects on partners, and each condition against answered. All 480 histories will be reported. No pilot was run beyond a technical test on excluded seed 9001.
