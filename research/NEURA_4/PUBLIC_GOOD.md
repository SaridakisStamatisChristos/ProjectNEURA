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

## Results

**Confirmed: with fixed partners, lying rises when checking makes mistakes and when it costs something. Not supported: that society is better off paying to check.**

| Primary comparison | Mean | 95% interval | Populations positive | Holm p | Outcome |
|---|---:|---:|---:|---:|---|
| Slope of lies on error rate | +0.176 | +0.094 to +0.257 | 41 of 48 | 1e-5 | Confirmed |
| Lies, optional_0.03 minus error_0 | +10.3 pp | +6.9 to +13.6 pp | 43 of 48 | 2e-6 | Confirmed |
| Net payoff, compulsory_0.01 minus optional_0.01 | -0.0011 | -0.0162 to +0.0141 | 25 of 48 | 0.89 | No difference detected |
| Own payoff from not checking, compulsory_0.01 | +0.0043 | +0.0036 to +0.0051 | 43 of 48 | 2e-6 | Confirmed |

| Condition | Checked | Lies | Accuracy | Replies | Net minus silence |
|---|---:|---:|---:|---:|---:|
| error_0 | 100% | 6.3% | 93.6% | 86.0% | +0.1066 |
| error_0.05 | 100% | 6.1% | 93.8% | 84.4% | +0.1065 |
| error_0.1 | 100% | 9.8% | 89.7% | 73.4% | +0.0881 |
| error_0.2 | 100% | 8.7% | 91.1% | 80.1% | +0.0984 |
| error_0.4 | 100% | 13.4% | 86.5% | 68.6% | +0.0777 |
| answered | 0% | 21.5% | 77.8% | 85.2% | +0.0855 |
| optional_0.01 | 21% | 14.8% | 84.6% | 81.8% | +0.0919 |
| compulsory_0.01 | 100% | 10.1% | 87.8% | 76.3% | +0.0908 |
| optional_0.03 | 8% | 16.5% | 83.3% | 88.6% | +0.0962 |
| compulsory_0.03 | 100% | 6.0% | 93.5% | 86.8% | +0.0943 |

**Agents save money by not checking, and societies did not measurably lose by it.** Compulsory checking gave fewer lies than optional checking at both prices, but no detectable payoff gain at 0.01 or at 0.03 (-0.0018, interval -0.0136 to +0.0100). The two together do not fit a public good. Declining to pay may simply be a reasonable choice here. The intervals still allow a gain of up to about 0.014 per day at price 0.01.

**Honesty was worth a modest amount.** Free, certain checking earned 0.0212 more than being unable to check (interval +0.0079 to +0.0345, unadjusted p 0.002). With prices of 0.01 and 0.03 the averages were +0.0053 and +0.0089 and both intervals included zero.

**Checking still limited lies when it was unreliable.** Even with 40% errors, lies were 8.1 pp below answered memory (interval -12.7 to -3.4 pp). The payoff advantage was clear at 0% and 5% error only.

**An explanation worth testing, not shown here.** Lies go mostly to rivals for the same limited places. A place one agent loses can be taken by another, so much of what a lie takes from its victim may be moved rather than destroyed.

## Limits

- Fixed partners only. Nothing here settles the noisy results among strangers.
- The switching test is short and freezes all habits, so it misses how partners would respond over time.
- Prices, errors and the rule that unchecked answers count as good are supplied.
- The first two comparisons were chosen after an earlier exploratory split. These populations are new, so this is a genuine confirmation, but of a narrower claim.
- Failing to detect a gain is not proof that there is none.

## Reproduce

```sh
python /path/to/NEURA_4/public_good.py
python /path/to/NEURA_4/check_public_good.py
```

The checker repeats the simulator tests, confirms that switching changes checking and leaves lying habits active, reruns three histories exactly and repeats the tests in [public_good_summary.json](public_good_summary.json). Raw results are in [public_good.json](public_good.json).
