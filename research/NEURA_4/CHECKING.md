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

## Results

**Checking declined sharply once it cost something. The evidence that lying rises as a result is suggestive, not confirmed: both lying comparisons narrowly missed the corrected 0.05 threshold.**

| Primary comparison | Mean | 95% interval | Populations positive | p | Holm p | Outcome |
|---|---:|---:|---:|---:|---:|---|
| Slope of lies on error rate | +0.233 | +0.027 to +0.440 | 17 of 24 | 0.030 | 0.059 | Expected sign, not confirmed |
| Checks, cost_0.03 minus cost_0 | -40.7 pp | -53.5 to -27.8 pp | 1 of 24 | 6e-6 | 2e-5 | Confirmed |
| Lies, cost_0.03 minus error_0 | +10.4 pp | +2.0 to +18.8 pp | 19 of 24 | 0.019 | 0.055 | Expected sign, not confirmed |
| Net payoff, cost_0.03 minus answered | -0.0015 | -0.0163 to +0.0134 | 10 of 24 | 0.84 | 0.84 | No difference detected |

Second-half averages. Final states count populations out of 24. Lapses are defined in the protocol.

| Partners | Condition | Checked | Lies | Accuracy | Replies | Net minus silence | Payoff change from always lying | Honest / deceptive / quiet | Lapses |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed | answered | 0% | 17.1% | 83.0% | 90.0% | +0.0947 | +0.0885 | 4 / 19 / 0 | 7 |
| Fixed | error_0 | 100% | 5.3% | 94.6% | 85.3% | +0.1101 | -0.0128 | 16 / 0 / 1 | 0 |
| Fixed | error_0.05 | 100% | 5.8% | 94.1% | 83.1% | +0.1034 | +0.0349 | 9 / 1 / 2 | 0 |
| Fixed | error_0.1 | 100% | 7.8% | 91.8% | 77.8% | +0.0981 | +0.0300 | 5 / 2 / 2 | 0 |
| Fixed | error_0.2 | 100% | 9.1% | 90.7% | 77.8% | +0.0938 | +0.0378 | 5 / 1 / 1 | 0 |
| Fixed | error_0.4 | 100% | 15.2% | 84.7% | 70.4% | +0.0783 | +0.0578 | 0 / 6 / 2 | 0 |
| Fixed | cost_0 | 63% | 10.1% | 89.8% | 90.3% | +0.1096 | +0.0396 | 4 / 5 / 1 | 1 |
| Fixed | cost_0.01 | 31% | 15.4% | 84.2% | 75.2% | +0.0844 | +0.0453 | 2 / 12 / 3 | 11 |
| Fixed | cost_0.03 | 16% | 15.2% | 84.6% | 81.5% | +0.0862 | +0.0675 | 4 / 16 / 2 | 6 |
| Strangers | answered | 0% | 38.7% | 56.6% | 46.2% | +0.0139 | +0.0018 | 3 / 5 / 13 | 3 |
| Strangers | error_0 | 100% | 20.1% | 78.9% | 59.7% | +0.0570 | -0.0358 | 9 / 2 / 5 | 0 |
| Strangers | error_0.05 | 100% | 26.0% | 71.2% | 48.7% | +0.0472 | -0.0198 | 4 / 2 / 12 | 0 |
| Strangers | error_0.1 | 100% | 25.0% | 68.5% | 39.3% | +0.0288 | -0.0105 | 0 / 3 / 15 | 0 |
| Strangers | error_0.2 | 100% | 36.0% | 61.7% | 26.7% | +0.0145 | -0.0086 | 2 / 1 / 12 | 0 |
| Strangers | error_0.4 | 100% | 28.9% | 63.7% | 35.8% | +0.0215 | -0.0041 | 0 / 3 / 11 | 0 |
| Strangers | cost_0 | 75% | 26.2% | 68.2% | 43.6% | +0.0361 | -0.0315 | 6 / 0 / 9 | 1 |
| Strangers | cost_0.01 | 37% | 22.7% | 75.2% | 40.1% | +0.0326 | -0.0019 | 2 / 5 / 13 | 4 |
| Strangers | cost_0.03 | 41% | 31.0% | 60.6% | 38.0% | +0.0194 | -0.0028 | 1 / 5 / 12 | 5 |

**Checking was not maintained by its users.** At cost 0.03, half the price of a message, agents checked 16% of answers with fixed partners. Even at no cost checking drifted down to 63%, because nothing directly rewards it.

**Costly checking earned no more than being unable to check.** The interval excludes differences beyond about 0.016 per day in either direction.

**The honesty result replicated.** On these new populations free, certain checking again gave fewer lies than answered memory (-15.2 pp, interval -24.0 to -6.3 pp, unadjusted p 0.002) and higher payoff (+0.0293, p 0.011). The honesty experiment had found -14.8 pp and +0.0359.

**Some error was tolerable.** Lies stayed below the answered level at error rates of 5% and 10% (unadjusted p 0.006 and 0.002). The payoff advantage was visible at 5% (+0.0211, p 0.009) and not at 10% or above.

## Exploratory: where the uncertainty comes from

These breakdowns were made after seeing the results.

With fixed partners alone the lying effects were clear: slope +0.251 (interval +0.114 to +0.388, 21 of 24 populations), and lies at cost 0.03 up 9.9 pp over certain checking (+3.9 to +15.9 pp, 18 of 24). Among strangers both had similar averages but intervals including zero. Many stranger societies fall quiet, so their lie shares rest on few answers. A later study restricted to fixed partners on 48 new populations confirmed both effects: [PUBLIC_GOOD.md](PUBLIC_GOOD.md).

An agent that always lies lost 0.013 per day with fixed partners under certain checking and gained 0.035 at 5% error. The difference is +0.048 (interval +0.003 to +0.092).

The pilot's sequence of honesty, idle checking and returning lies did not hold up as a distinctive pattern. Lapses occurred in 11 and 6 of 24 fixed-partner histories at costs 0.01 and 0.03, but also in 7 of 24 under answered memory, where checking is impossible and its share is zero by definition.

## Sensitivity of the honesty result

Verified minus answered memory, six populations per row, descriptive.

| Setting | Partners | Lies | Fewer lies | Net payoff | Higher net |
|---|---|---:|---:|---:|---:|
| cost = 0.03 | Fixed | -7.8 pp | 5 of 6 | +0.025 | 4 of 6 |
| cost = 0.03 | Strangers | -22.7 pp | 6 of 6 | +0.098 | 6 of 6 |
| cost = 0.12 | Fixed | -24.7 pp | 6 of 6 | +0.023 | 3 of 6 |
| cost = 0.12 | Strangers | -15.8 pp | 3 of 6 | +0.019 | 3 of 6 |
| rate = 0.001 | Fixed | -19.9 pp | 6 of 6 | +0.022 | 3 of 6 |
| rate = 0.001 | Strangers | -15.7 pp | 3 of 6 | +0.016 | 3 of 6 |
| rate = 0.004 | Fixed | -15.2 pp | 6 of 6 | +0.031 | 5 of 6 |
| rate = 0.004 | Strangers | -20.3 pp | 4 of 6 | -0.001 | 3 of 6 |
| sd = 0.15 | Fixed | -19.4 pp | 6 of 6 | +0.022 | 4 of 6 |
| sd = 0.15 | Strangers | -29.3 pp | 5 of 6 | +0.062 | 4 of 6 |
| sd = 0.6 | Fixed | -14.9 pp | 5 of 6 | +0.019 | 5 of 6 |
| sd = 0.6 | Strangers | -15.3 pp | 5 of 6 | +0.029 | 6 of 6 |
| lr = 0.25 | Fixed | -11.0 pp | 4 of 6 | +0.016 | 2 of 6 |
| lr = 0.25 | Strangers | -0.3 pp | 4 of 6 | +0.041 | 6 of 6 |
| lr = 1 | Fixed | -18.0 pp | 6 of 6 | +0.037 | 6 of 6 |
| lr = 1 | Strangers | -29.9 pp | 4 of 6 | +0.077 | 4 of 6 |

Average lies were lower with verified memory in all 16 combinations and in 78 of 96 paired histories. Average payoff was higher in 15 of 16 and in 67 of 96. At learning rate 0.25 among strangers the difference in lies was negligible.

## Limits

- Unchecked answers are recorded as good. If they left the record unchanged, or counted slightly against a partner, checking might pay better.
- Checking and the error rate are supplied. Agents cannot improve their checking or share what they find.
- Errors hit good and bad answers equally.
- Costs and errors were varied separately, never together.
- Agents start by checking 88% of answers. Starting from none was not tested.
- Other limits are those of the honesty experiment.

## Reproduce

```sh
python /path/to/NEURA_4/checking.py
python /path/to/NEURA_4/check_checking.py
```

The checker confirms that the simulator equals honesty.c under both memory types, tests check rates, costs and errors against known values, reruns three histories exactly and repeats the tests in [checking_summary.json](checking_summary.json). Raw results are in [checking.json](checking.json).
