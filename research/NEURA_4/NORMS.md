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
