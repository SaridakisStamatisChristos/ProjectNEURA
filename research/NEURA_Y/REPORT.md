# Series 05 • feedback, turnover and growth

**Agents used replies selectively. The joint test for interactive repair failed.** On 30 fresh pairs, dialogue solved 78.76% of hidden cases, trained one-way 77.01%, dummy 62.96% and replay 62.24%. The optimal one-way system solves 81.25% using the same six bits. Eleven dialogue pairs beat that ceiling. The average missed it by 2.49 percentage points. All dialogue pairs solved all clear cases.

Holding the listener state and first token fixed while substituting a reply from a different row at the sender cost 32.09 points on hidden cases and 0.63 points on clear cases. All 30 contrasts were positive. Shuffling the final token cost 37.80 points on hidden cases. In 14 pairs the preferred hidden reply for every row was independent of the first token across all four possible opening tokens. The supplied turn order and reply-gated head allow simple routing. These results do not establish that the agents diagnosed a misunderstanding or invented questions. The two designs also differ in parameter counts. The exact benchmark bounds every six-bit one-way strategy on this distribution.

## Audit trail

The first five dialogue pilots cleared feasibility. The first turnover pilots cleared it in only three of five populations. The privileged perception and engineered channel checks passed. Increasing only the turnover learning rate from .03 to .09 produced five passes on fresh seeds. Growth retained .03. All pilot records are separate from inference. A premature pilot scoring attempt encountered a missing growth file. A later worker signature edit interrupted pilot adaptation during process startup. Scoring resumed from completed arrays with the original seeds and unchanged adaptation rate. No completed population was excluded.

The evidence package includes per-batch decisions in trial order, final policies, population boundary snapshots, deterministic generators, evaluation arrays, individual results and a SHA-256 manifest. The optimizer state is not a training checkpoint. Run bash replay.sh inside NEURA_Y with Python 3.12.16 and NumPy 2.3.5. Existing arrays are rescored. Missing runs are trained. Use a separate empty data directory for full retraining. The sibling NEURA_X summary supplies the earlier eight p-values. The independent replay script checks frozen decisions, interventions and growth/turnover scores. This is a second calculation by the same author within the same environment. CI exercises small fixtures and rechecks committed statistics. It does not rerun confirmation training.

## Turnover and growth

With 12 agents and four waves of three replacements, early team accuracy was 86.75% in stable communities, 81.87% with shuffled partners and 35.41% with complete resets. Stable communities won all 30 comparisons but missed the ten-point requirement. On interactions involving newcomers, stable communities averaged 66.52% versus 68.61% with shuffling. Resident pairs can drive the pooled effect. Transmission remains unestablished.

| Primary difference, percentage points | Mean | Paired 95% interval | Wins / ties | Holm p | Decision |
|---|---:|---:|---:|---:|---|
| Y2 dialogue over strongest control | −2.49 | −5.07 to −0.01 | 11 / 2 | 1 | Fail |
| Y3 hidden minus clear reply cost | 31.47 | 28.03 to 34.79 | 30 / 0 | 1.02e−8 | Pass |
| Y4 turnover over strongest control | 4.88 | 4.31 to 5.43 | 30 / 0 | 1.02e−8 | Fail |

The original eleven-test family is complete. U3, W3 and Y3 individually clear the statistical rule. Neither W nor Y clears its joint criteria.

| Available dots | Median decisions to criterion among successes | Censored | Mean correct distinctions | Stranger before | After 10k |
|---|---:|---:|---:|---:|---:|
| 2 | 3,000 | 0 | 2 | 40.00% | 100% |
| 3 | 8,000 | 0 | 3 | 27.78% | 97.78% |
| 4 | 14,000 | 1 | 3.97 | 22.50% | 90.83% |

At the boundaries, every pair produced as many distinct packets as available positions. No new position took a previously used packet from the preceding boundary. Existing positions changed packet on average 0.40 and 0.47 times per pair across the two expansions. Previously learned positions retained perfect greedy accuracy. The four physical symbols never changed. This measures a small learned lookup system. A single block clearing the acquisition cutoff does not guarantee sustained accuracy. Stranger pairs overlap in a ring. Both partners could adapt, so these descriptive gains include relearning.

Total training and adaptation volume was 51.8 million decisions, including 48 million in confirmation before adaptation, 2.75 million in pilots and 1.05 million in adaptation. The exhaustive evaluation grids are additional.
