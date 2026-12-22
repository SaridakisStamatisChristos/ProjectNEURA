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

## Results

**Yes, on average, but only memory of whether an answer was true. Memory of whether someone answered kept agents talking and taught them to deceive rivals.** All four primary comparisons went in the expected direction.

| Primary comparison | Mean | 95% interval | Populations in expected direction | Holm p |
|---|---:|---:|---:|---:|
| Lies among answers, verified minus answered | -14.8 pp | -20.4 to -9.2 pp | 19 of 24 | 5e-5 |
| Accuracy, verified minus answered | +15.8 pp | +10.1 to +21.5 pp | 19 of 24 | 5e-5 |
| Net payoff, verified minus answered | +0.0359 | +0.0232 to +0.0485 | 19 of 24 | 4e-5 |
| Answered memory, lies to rivals minus lies to others | +31.2 pp | +24.2 to +38.2 pp | 23 of 24 | 4e-6 |

Second-half averages for each cell. The last column counts populations, out of 24, that ended speaking honestly, speaking deceptively or quiet. The rest were in between.

| Partners | Memory | Start | Replies | Lies to rivals | Lies to others | Accuracy | Net minus silence | Honest / deceptive / quiet |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Fixed | none | zero | 31.1% | 36.2% | 7.9% | 84.7% | +0.0195 | 0 / 0 / 7 |
| Fixed | none | established | 34.9% | 25.3% | 9.3% | 86.6% | +0.0286 | 0 / 1 / 7 |
| Fixed | answered | zero | 92.0% | 53.0% | 8.0% | 80.2% | +0.0934 | 1 / 21 / 0 |
| Fixed | answered | established | 87.2% | 60.4% | 9.0% | 77.4% | +0.0881 | 0 / 19 / 3 |
| Fixed | verified | zero | 89.1% | 9.0% | 1.4% | 96.6% | +0.1162 | 15 / 0 / 0 |
| Fixed | verified | established | 90.9% | 19.6% | 3.4% | 92.6% | +0.1149 | 11 / 1 / 1 |
| Fixed | answered | cannot lie | 75.7% | 0.0% | 0.0% | 99.5% | +0.0990 | 16 / 0 / 1 |
| Fixed | verified | cannot lie | 69.5% | 0.0% | 0.0% | 99.8% | +0.0917 | 12 / 0 / 4 |
| Strangers | none | zero | 10.9% | 34.8% | 36.0% | 63.9% | -0.0085 | 0 / 0 / 19 |
| Strangers | none | established | 8.4% | 22.4% | 25.0% | 74.5% | -0.0062 | 0 / 0 / 23 |
| Strangers | answered | zero | 46.1% | 49.1% | 37.6% | 56.4% | +0.0195 | 2 / 4 / 9 |
| Strangers | answered | established | 39.4% | 43.5% | 26.7% | 65.3% | +0.0018 | 0 / 8 / 12 |
| Strangers | verified | zero | 57.0% | 29.0% | 19.0% | 76.5% | +0.0548 | 8 / 0 / 9 |
| Strangers | verified | established | 57.9% | 28.5% | 20.2% | 76.7% | +0.0603 | 4 / 3 / 10 |
| Strangers | answered | cannot lie | 53.2% | 0.0% | 0.0% | 94.6% | +0.0581 | 11 / 0 / 9 |
| Strangers | verified | cannot lie | 44.7% | 0.0% | 0.0% | 95.9% | +0.0474 | 10 / 0 / 12 |

**Deception was selective and paid.** With fixed partners and answered memory, agents lied in 53 to 60% of answers to rivals and 8 to 9% of answers to others, while replying about 90% of the time. An agent that always lied gained 0.0365 per day averaged over answered-memory histories, positive in 24 of 24 populations. One that never lied lost 0.0107.

**Checking the answer reversed that.** Under verified memory an always-lying agent lost 0.0251 (interval -0.0435 to -0.0067). Across the 96 histories where lying was possible, 38 ended honest and 4 deceptive, against 3 and 52 under answered memory.

**Even deceptive talk beat silence.** Answered memory earned 0.0507 more than silence, in 24 of 24 populations. That came mostly from fixed partners, where lies were aimed at rivals and answers were still right 77 to 80% of the time. Among strangers the gain was small.

**The option to lie had a price only without verification.** Compared with the no-lying reference, net payoff fell by 0.0278 under answered memory (interval -0.0450 to -0.0107). Under verified memory no loss was detected (+0.0171, interval -0.0000 to +0.0341).

## Limits

- Honesty was not assured. Under verified memory 20 of 96 histories ended quiet, nearly all among strangers, and lies still made up 21 to 22% of answers there. Averages for quiet societies rest on few answers, where lying habits drift without much selection.
- Five of 24 populations went against each of the first three predictions.
- With fixed partners, refusing outright was not clearly punished under verified memory, so talk remained exploitable even where honesty held.
- Askers detect falsehood perfectly after the fact and cannot tell a lie from an honest mistake. Verification is free. Costly or noisy checking was not tested.
- Lies name a random wrong place. Agents cannot plan deception, warn others or build public reputations. Each record is private to one pair.
- The ability to recognise a rival is supplied, and so is separate control of lies to rivals. The model does not show agents discovering that distinction. It shows selection making use of it.
- Agents start mostly honest. In pilots that began with half of answers false, honesty was reached less often.
- The other supplied parts and the reduced table-based model are as in the origin experiment. No sensitivity sweep was run here. One was added later in [CHECKING.md](CHECKING.md).

Memory-based punishment of defectors is standard in reciprocity theory, and signaling with conflicting interests is well studied. No novelty is claimed.

## Reproduce

Requirements are those of the origin experiment.

```sh
python /path/to/NEURA_4/honesty.py
python /path/to/NEURA_4/check_honesty.py
```

The checker confirms that the simulator matches origin.c when lying is off, tests lie rates and accuracy against values known in advance, reruns three histories exactly and repeats the tests in [honesty_summary.json](honesty_summary.json). Raw results are in [honesty.json](honesty.json).
