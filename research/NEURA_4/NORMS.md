# NEURA v4 • Can a norm of returning help take hold?

## Protocol, fixed before the confirmatory run

[Earlier experiments](REFUSAL.md) found that agents rewarded only for their own harvest stop answering, and that individual learning did not produce rewards for help. Here agents can also copy the social habits of agents who earned more. No agent is rewarded for another's harvest and no rule favors reciprocity.

Each population keeps its own frozen language. It is copied into 16 separate villages of 16 agents, 256 agents in total. Agents meet only inside their village. Each day all agents are paired, either always with the same partner (pool 2) or with a random villager (pool 16). Each agent can ask, and can answer its partner. Requests, private visibility of 0.4, the four ticks, site capacity and the cost of 0.06 per request and reply follow the earlier experiments. Pairing removes inbox contention.

Social habits are 34 numbers: when to ask, whether and when to answer, and four weights on the private record of this partner (last help, last refusal, and running rates of both). Each day an agent looks at a random member of the whole population with probability 0.002 and copies its habits with probability 1/(1+exp(-80 x payoff difference)). Payoffs are own net rewards averaged over roughly 333 days. Each copied number gets normal noise with standard deviation 0.3. Language is never copied or changed. Individual gradient learning is off.

Factors, 2 x 2 x 2: partner pool (2 or 16), starting habits (naive zeros, or founders who usually answer and refuse after a refusal), and memory (readable or hidden). Hidden-memory founders have identical habits that cannot take effect. Memory conditions share random seeds.

Twelve populations, seeds 40701-40712. Every history runs 60,000 days. The first half is discarded. The population is the unit of analysis, averaging over the other factors.

Primary, two-sided exact sign-flip tests with Holm correction over the two:

1. Net payoff in the second half, memory minus hidden memory.
2. Net payoff in the second half with memory, minus silence.

Secondary and unadjusted: the same comparisons in each cell, time spent above 80% and below 20% replies, replies after help and after refusal, the payoff change when one agent per partner pool stops answering, and payoff after moving only the habits into a different population with another language.

Design values were chosen in pilots on seeds 40801 and 40802, which are excluded. Those pilots showed both lasting cooperation and collapse, so the outcome is not known in advance. All 96 histories will be reported.

## Results

**With readable memory, agents paid only for their own harvest kept answering each other, and earned more than silence, in all 12 populations.** Hiding the memory removed most of the gain.

| Primary comparison, net payoff per agent-day | Mean | 95% interval | Populations positive | Holm p |
|---|---:|---:|---:|---:|
| Memory minus hidden memory | +0.0564 | +0.0407 to +0.0721 | 12 of 12 | 0.001 |
| Memory minus silence | +0.0907 | +0.0785 to +0.1029 | 12 of 12 | 0.001 |

Second-half averages by cell. Final counts give populations above 80% and below 20% replies in the last 3,000 days.

| Partners | Start | Memory | Replies | Net minus silence | Final >80% / <20% | Payoff change from refusing everyone |
|---|---|---|---:|---:|---:|---:|
| Fixed | Naive | Yes | 65.7% | +0.0759 | 8 / 2 | +0.0435 |
| Fixed | Naive | Hidden | 33.4% | +0.0270 | 0 / 1 | +0.0311 |
| Fixed | Founders | Yes | 90.7% | +0.1146 | 10 / 0 | +0.0048 |
| Fixed | Founders | Hidden | 63.5% | +0.0782 | 1 / 0 | +0.0656 |
| Strangers | Naive | Yes | 46.9% | +0.0480 | 3 / 6 | +0.0011 |
| Strangers | Naive | Hidden | 12.2% | -0.0127 | 0 / 11 | +0.0031 |
| Strangers | Founders | Yes | 98.1% | +0.1242 | 12 / 0 | **-0.0671** |
| Strangers | Founders | Hidden | 42.9% | +0.0445 | 1 / 5 | +0.0138 |

Strangers with memory and cooperative founders were the most stable society. Replies never fell below 83% in any 3,000-day block of the second half, and an agent that stopped answering lost 0.067 per day on average (12-population interval -0.106 to -0.028). Agents answered 98.9% of the time after help and 55.8% after a refusal.

From naive starts, cooperation could emerge but was not assured. In a check made after the results, 15 of 48 memory histories dropped below 20% replies at some point and five of them later passed 80%. In hidden-memory societies 22 of 48 dropped below 20% and none recovered. With naive starts and strangers, half of the memory populations ended collapsed.

The habits also worked away from home. Moved alone into a population with a different language, the founder-memory-stranger habits still earned +0.1256 over silence, against +0.1242 in their own.

## Limits

Reciprocity through memory is a classic result in evolutionary game theory. What is tested here is whether it can sustain signaling that a population learned earlier. The language itself was learned with cooperative incentives and is frozen, so this does not show selfish agents inventing a language. The experimenter supplied the pairing, the memory record with separate help and refusal entries, the copying rule and the founders' habits. Copying the better-paid is a selection process, not agents reasoning about fairness. Naive agents start by answering about 64% of eligible requests, not from zero.

In fixed pairs with naive starts, agents were forgiving enough that refusing still paid, so cooperation there is not proven stable. Several hidden-memory societies were still declining at day 60,000, and longer runs may widen the gap. The refusal test lasted 3,000 days with all other habits frozen. Secondary intervals are unadjusted. Copying settings were chosen in pilots and no sensitivity sweep was run. Results are not directly comparable with the inbox experiments because pairing removes contention.

## Reproduce

Requires gcc, Python 3.12 and NumPy 2.3.5. The recorded run used Python 3.12.3 on an AVX-512 machine. Other processors or compilers may round differently and give different histories. The working directory needs society_data and dialogue_data for all 12 seeds, which [refusal.py](refusal.py) creates.

```sh
python /path/to/NEURA_4/norms.py
python /path/to/NEURA_4/check_norms.py
```

The checker compares the C simulator with the original networks, reruns two complete histories and repeats the analysis. [norms.json](norms.json) holds all 96 histories and [norms_summary.json](norms_summary.json) the tests.
