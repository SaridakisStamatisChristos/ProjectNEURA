# NEURA v4 • Can selfish agents invent the language too?

## Protocol, fixed before the confirmatory run

In [the norms experiment](NORMS.md) the language had been learned earlier with cooperative rewards and was frozen. Here it starts from nothing. All 256 agents of a population begin with random, meaningless vocabularies and neutral habits, and each is paid only for its own harvest minus its own costs.

This is a smaller model than the original networks. Requests and replies are one symbol out of eight. Each agent holds two 4 x 8 tables, one for needs and one for places, in place of the neural speaker and listener. Village size, pairing, costs, ticks, private visibility, site capacity and the 34 social habits are those of the norms experiment.

Three mechanisms act together. Each agent adjusts its vocabulary by policy gradient on its own net payoff for that day. Agents look at a random member of the population with probability 0.002 per day and copy its habits and vocabulary, with noise, more often if it earned more. Agents can read a private record of whether this partner last answered them.

| Condition | Change from full |
|---|---|
| full | None |
| no_memory | The partner record is hidden |
| separate | Each agent has unrelated tables for speaking and listening. In full, one table serves both |
| words_not_copied | Only habits are copied |
| no_learning | Vocabularies change only by copying and noise |
| cooperative | Vocabulary learning is also rewarded by the partner's payoff. Reference only |

Each condition runs with fixed partners and with random villagers, for 24 new populations (50001-50024), 150,000 days each. The second half is analysed. The population is the unit, averaging the two partner settings.

Primary outcome: net payoff. Five two-sided exact sign-flip tests with Holm correction: full minus silence, and full minus each of no_memory, separate, words_not_copied and no_learning.

Secondary and unadjusted, per cell: accuracy of uninformed agents after an answer (chance 25%), replies, payoff when all marks are replaced by random ones, payoff change for an agent that stops answering, and counts of populations whose final 15,000 days have a working language (accuracy above 90%), a used one (also replies above 80%) or an unused one (also replies below 20%). Agreement between vocabularies is compared across villages and across populations.

Values were chosen in pilots on seeds 9001-9003, which are excluded. In those pilots full, no_memory and words_not_copied produced some language, while separate and no_learning did not. Partner loyalty was unstable, so sustained use is uncertain. All 288 histories will be reported.
