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

## Results

**Yes, in this model. Agents paid only for their own harvest invented a language from random vocabularies and earned more than silence in all 24 populations.**

| Primary comparison, net payoff per agent-day | Mean | 95% interval | Populations positive | Holm p |
|---|---:|---:|---:|---:|
| Full minus silence | +0.0795 | +0.0657 to +0.0932 | 24 of 24 | 6e-7 |
| Full minus no_memory | +0.0626 | +0.0471 to +0.0780 | 23 of 24 | 7e-7 |
| Full minus separate | +0.0805 | +0.0669 to +0.0942 | 24 of 24 | 6e-7 |
| Full minus words_not_copied | +0.0631 | +0.0488 to +0.0774 | 23 of 24 | 7e-7 |
| Full minus no_learning | +0.0803 | +0.0666 to +0.0940 | 24 of 24 | 6e-7 |

Second-half averages. The last column counts populations with a working, used and unused language at the end, out of 24.

| Partners | Condition | Accuracy | Replies | Net minus silence | Working / used / unused |
|---|---|---:|---:|---:|---:|
| Fixed | full | 99.7% | 70.6% | +0.0928 | 24 / 14 / 1 |
| Fixed | no_memory | 99.5% | 40.3% | +0.0460 | 24 / 1 / 7 |
| Fixed | separate | 25.9% | 25.6% | -0.0012 | 0 / 0 / 0 |
| Fixed | words_not_copied | 60.6% | 87.8% | +0.0338 | 0 / 0 / 0 |
| Fixed | no_learning | 26.0% | 21.8% | -0.0010 | 0 / 0 / 0 |
| Fixed | cooperative | 99.9% | 68.7% | +0.0923 | 24 / 11 / 3 |
| Strangers | full | 92.4% | 61.7% | +0.0661 | 17 / 9 / 5 |
| Strangers | no_memory | 99.3% | 6.5% | -0.0124 | 24 / 0 / 23 |
| Strangers | separate | 27.2% | 31.8% | -0.0011 | 0 / 0 / 0 |
| Strangers | words_not_copied | 25.6% | 35.7% | -0.0010 | 0 / 0 / 0 |
| Strangers | no_learning | 26.2% | 32.4% | -0.0008 | 0 / 0 / 0 |
| Strangers | cooperative | 99.8% | 69.5% | +0.0840 | 24 / 18 / 6 |

**Memory did not create the language. It kept the language in use.** Every no_memory population invented a working language. Among strangers, 23 of 24 then almost stopped speaking it.

**Three ingredients were needed for a complete language here:** one vocabulary for speaking and listening, individual learning, and copying words. Without copied words, fixed pairs reached 60.6% accuracy.

**The marks carry the meaning.** Replacing them with random marks cut accuracy to 25% and lowered payoff by 0.179 with fixed partners and 0.115 with strangers.

**Independent populations invented different languages.** An agent understood another village of its own population 99.9% of the time with fixed partners and 95.0% with strangers. Between populations understanding was at chance, 25.6% and 24.9%. Villages exchange words through copying, so agreement within a population is expected.

Cooperative vocabulary rewards gave no clear gain over full: full minus cooperative was -0.0087 (interval -0.0276 to +0.0103), a comparison not planned in advance.

## Sensitivity, exploratory

Message cost, copying rate, habit noise and learning rate were each halved and doubled on six further populations. Accuracy with memory stayed between 65% and 100%. Memory had the higher mean payoff in all 16 setting and partner combinations, and in 85 of 96 paired histories. Gains among strangers were small in several settings, down to +0.010 at double message cost. Raw values are in [origin_sweep.json](origin_sweep.json).

## Limits

- A language here means eight symbols for four needs and four places, one symbol per message. There is no grammar and no open-ended talk.
- Using one vocabulary for speaking and listening is supplied. It makes speakers use words as they understand them, so deliberate lying and babbling are not available as strategies.
- Village life, pairing, the partner record, the copying rule and the ask-and-reply structure are also supplied. Copying the better-paid is population-level selection, although no agent is paid for another's harvest.
- Neutral starting habits answer about 63% of eligible requests. Starting from silence was not tested.
- Sustained use is not guaranteed. With memory, 1 of 24 fixed-partner and 5 of 24 stranger populations ended with a working but unused language, and 7 stranger populations ended below 90% accuracy. With fixed partners, an agent that stopped answering still gained 0.042 on average, so that cooperation is exploitable.
- Tables replace the original neural networks. This is a result about a reduced NEURA model.

## Related work

The parts are established. Payoff-driven imitation of word tables with a separate speaking and hearing matrix is the [evolutionary language game](https://arxiv.org/abs/0710.3256). Naming-game studies already discuss [why costly speech to non-kin needs explaining](https://arxiv.org/abs/0810.3442). Communication between agents with [partly conflicting interests](https://arxiv.org/abs/2101.10276) has been studied, as has [learning reciprocity by imitation](https://arxiv.org/abs/2311.02365). What may be of interest is the separation between inventing a language and keeping it in use. Only a brief search was made, so no novelty is claimed.

## Reproduce

Requires gcc, Python 3.12 and NumPy 2.3.5. No earlier data are needed. The recorded run used Python 3.12.3 on an AVX-512 machine; other processors or compilers may give different histories.

```sh
python /path/to/NEURA_4/origin.py
python /path/to/NEURA_4/check_origin.py
python /path/to/NEURA_4/origin_sweep.py
```

The checker compares the C code with a separately written Python version, reruns three histories exactly and repeats the tests in [origin_summary.json](origin_summary.json).
