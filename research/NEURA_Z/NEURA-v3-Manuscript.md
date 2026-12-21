# Learned signals in finite cooperative games

## Evidence for familiar communication and the limits of transfer

Project NEURA v3 • Research manuscript draft • 21 December 2026

### Abstract

Can independently trained agents invent signals that work beyond familiar encounters? We tested this question in finite games with designed perception, a terminal team reward and a fixed communication budget. No token was assigned a meaning by the experimenter. Across 30 original pairs, familiar target accuracy was 47.25% and the mean paired advantage over the stronger silent or shuffled control was 44.64 percentage points. The same agents chose none of the withheld targets correctly. A separate dialogue game revealed strong dependence on listener feedback, yet the learned protocol fell short of an optimal one-way strategy on average. Our findings support useful local codes. The experiments leave productive recombination, role binding, hierarchical reuse, interactive repair and cultural transmission unestablished.

### Experimental question

A message can improve a decision through an arbitrary association between a whole packet and an action. A stronger account predicts that a learned component can be reused in an unfamiliar combination, extended to a deeper relation or interpreted by someone new. Our tests distinguish these cases by intervening on messages, withholding targets and introducing new partners. Autonomy here refers to how conventions were learned within supplied tasks. The observer defined the scenes, sensors, permitted actions, reward, architectures and bandwidth.

### Design and inference

Each learner started from private random weights and observed only the designated inputs, channel and team outcome. In the main visual task the sender saw an image and the listener chose from a shuffled tray. The primary channel carried three symbols from four possibilities, or six bits. The 64 possible packets suffice for a whole-object code for 64 objects. Thus accurate familiar communication alone provides little reason to infer a grammar.

Each original primary comparison used 30 paired populations. Pilot observations remained outside inference. The unit of analysis was the population. Repeated rendered views were correlated, often identical after preprocessing. We compared each primary score with its strongest specified control within each population. Positive results required a mean gain of at least ten percentage points, a positive lower endpoint of a two-sided 95% paired percentile interval from 10,000 population resamples, and a one-sided exact sign test adjusted by Holm at .05. Ties were removed only for the sign test. Joint edits also required at least 50% absolute success. Eleven tests formed the original family. The subsequent internal replication used a separate two-test family.

### Results across the original campaigns

**Familiar signaling and withheld combinations.** Eight silhouettes crossed with eight surface patterns gave 64 objects. Per population, 40 served as training targets, eight as development targets and 16 as sealed targets. Each component occurred in five training and two sealed combinations. All objects appeared in training trays. The listener could learn to avoid objects that only ever appeared as distractors. Across 76,800 familiar decisions there were 36,288 hits. Across 30,720 withheld decisions there were zero. A privileged observer given the test support and one component can solve half the sealed cases. The primary withheld comparison therefore had a −50 point gain. The primary edit test also failed.

A matched 40-candidate study measured the effect of removing withheld distractors. At 200,000 decisions, accuracy rose from 4.41% with exposure to 14.01% without. A second hidden regime with a different split graph reached 12.44%. Neither contrast cleared ten points. In a separate three-factor task withheld accuracy was 28.54% versus 2.51% shuffled and 20.91% for the whole-message model. The latter gap was too small for the planned criterion. These differences caution against attributing every failure to the same cause.

**Roles and sequence.** In a four-choice directed-event test, accuracy was 95.25% versus 89.08% for a separately trained sorted-message listener. That 6.17 point advantage failed the rule. A targeted edit yielded 64.33% joint success and passed against the stronger of random edits and reversed messages. Both tests were required for role binding. On an exploratory 40-choice test, joint reversal success dropped to 7.25%. The small tray supplied substantial information about the possible participants.

**Depth.** In the two chain worlds, depth-two accuracy was 100% and 98.33%. At depth three it dropped to 50% and 49.17%, near the 50% shortcut benchmark. Neither the deeper task nor subtree exchange and transfer met the requirements. New depth also activated previously unused sensor positions. The design cannot isolate failure of abstract structure from inadequate visual exposure.

**Interaction.** A sender saw a dot in each of four rows. A listener knew which row mattered. One-way transmission can encode three positions exactly and guess the fourth, scoring 81.25%. With at most 64 response vectors, at least 192 of 256 grids must contain an error, proving this optimum on uniform hidden trials. A designed reply can name the row and allow a perfect response. Learned dialogue scored 78.76%, trained one-way 77.01%, dummy 62.96% and replay 62.24%. Substituting other rows' replies only at the sender cost 32.09 points on hidden trials and 0.63 points on clear trials. Feedback was useful, but a reply-gated routing mechanism can produce this pattern. In 14 of 30 pairs the preferred hidden reply was insensitive to every possible opening token across all rows.

**Turnover and growth.** Four successive replacements of three agents in populations of twelve gave early accuracy of 86.75% with stable communities, 81.87% with shuffled partners and 35.41% with full resets. The mean advantage over shuffling missed the effect threshold despite 30 wins. Newcomer-involved accuracy was 66.52% versus 68.61% with shuffling. A separate four-position experiment found learned distinctions could grow while old responses stayed correct. Unfamiliar partners initially scored 22.50% and reached 90.83% after 10,000 shared decisions. Both agents could relearn. These overlapping pairings are descriptive.

### Internal replication

The selection rule retained withheld transfer regardless of earlier success and selected familiar signaling because the more demanding structural claims had failed. We independently programmed scene generation, scheduling and evaluation while retaining the original learner and alignment. The renderer varied translation, half-image shear and brightness. The supplied normalization erased these variations. A dense 72-to-32 projection, tanh recurrence and local policy gradients were used. Each of five treatments trained for 200,000 decisions on each of 30 fresh splits. The main arm supplied a halfway checkpoint. Separate pilots used 50,000 decisions per treatment. The held-out answers were evaluated with frozen models.

The fresh pairs achieved 33,216 correct familiar responses in 76,800 trials (43.25%), versus 2.50% with silence and 2.47% with shuffled packets. The stronger control was selected separately within each pair. The paired advantage was 40.65 percentage points (95% interval 37.96 to 43.37). All 30 pairs improved, with adjusted p = 1.86 × 10⁻⁹. Deletion scored 2.42%. The primary listener again made zero correct choices out of 30,720 sealed trials. The V1 contrast was −50.00 points in every population (adjusted p = 1). The repeated null is evidence about this protocol. It does not imply a general limit on neural communication.

### Could simpler rules explain the scores?

| Receiver or comparison | Familiar accuracy | Withheld accuracy |
|---|---:|---:|
| Learned system | 43.25% | 0% |
| Whole-packet table | 48.42% | 0% |
| Sampled packet frequencies | 46.83% | 0% |
| Unigram | 46.42% | 0% |
| Adjacent bigram | 46.92% | 0% |
| Nearest familiar replay | 43.25% | 0% |
| Position only | 1.55% | 1.60% |
| Split only | 2.50% | 6.25% |
| Uniform random guesses | 1.62% | 1.54% |

The lookup observer saw one labeled greedy packet for each of the 40 familiar targets. This makes its familiar result an in-sample association test under invariant rendering. The frequency and sequence observers saw 200,000 sampled packets and familiar referent identities. They used 64 by 64 count tables or per-referent local token counts. The unigram model ignores order. The bigram model conditions each symbol on the previous one. Both use unit smoothing. The nearest sender stored 40 aligned examples and their frozen packets. These observers have supervisory information or access to a fitted sender unavailable to the autonomous learners. They answer whether simple associations suffice on this distribution. They cannot establish that the trained listener implements any particular rule. Observers constrained to output familiar referents necessarily fail on held-out targets.

A single fixed tray position chosen from the training records performed near random. A predictor with privileged knowledge of the evaluation split can always select a member of its support. The corresponding 6.25% held-out accuracy exceeds the trained system. This is compatible with a learned tendency to avoid distractors. It does not identify a unique cause of the transfer failure.

### Sensitivity

| Treatment | Familiar accuracy | Mean gain over stronger control | Pairs below 10 points | Held out |
|---|---:|---:|---:|---:|
| Three four-way decisions | 43.25% | 40.65 points | 0 | 0% |
| Half training budget | 41.42% | 38.84 points | 0 | 0% |
| Single 64-way decision | 35.00% | 32.37 points | 0 | 0% |
| Six binary decisions | 28.92% | 26.38 points | 3 | 0% |
| Skewed training distribution | 34.92% | 32.30 points | 0 | 0% |

No treatment erased the mean familiar effect. Binary communication was weakest, with three lineages below the effect threshold, including one at silent accuracy. The architecture comparison changes sender parameter count. Binary messages require more recurrent transitions. The half-budget result uses an earlier state of the main model. The same full-budget silent benchmark was used throughout. These comparisons are descriptive. No treatment restored first-choice held-out success.

### Interpretation and remaining work

The most reproducible finding is that learned packets improve decisions on previously rewarded targets. The same result is compatible with an arbitrary finite codebook. Transfer depends on the treatment of distractors. The limited sensor distribution, engineered alignment, finite closed trays and single learner family restrict broader claims. The dialogue and population games show selective information use and adaptation within supplied structures. They do not establish an autonomous language.

The internal replication used new splits and separately written generation and scoring code. It shared authorship, policy code and the perception transform with the original. An independent implementation by a separate investigator remains outstanding. The external protocol asks that investigator to retain the failed transfer endpoint and disclose changes to the task. No claim of external validation, general linguistic competence or human-like grammar follows from these experiments.

### Reproducibility record

The Series 01–05 reports document the original campaigns and their negative results. The Z0 ledger fixes selection. Series 06 records the methods at 0ff176b, the five pilot outcomes and splits at 3f46241, all training hashes at 9ba210a and frozen outcomes at e10a206. It adds 30 million confirmation and 1.25 million pilot decisions. A separate forward calculation replays the primary policies and competitors. The portable records regenerate the ordered choice vectors and check their digests. The original eleven tests and the two replication tests remain separate. The private evidence includes the logs, weights, evaluation decisions and reproduction code. No optimizer resume state is implied.

### Statistical appendix

Gains and intervals are percentage points. The verdict applies to the individual criterion. Joint claims still require every specified component.

#### Original family

| Test | Mean | 95% interval | Wins | Ties | Adjusted p | Criterion |
|---|---:|---:|---:|---:|---:|---|
| U3 | 44.64 | 40.89 to 48.15 | 30 | 0 | 1.02e-08 | Pass |
| V1 | -50.00 | -50.00 to -50.00 | 0 | 0 | 1 | Fail |
| V3 | 0.00 | 0.00 to 0.00 | 0 | 30 | 1 | Fail |
| W2 | 6.17 | 1.67 to 10.92 | 18 | 3 | 0.427 | Fail |
| W3 | 35.51 | 28.28 to 42.92 | 29 | 0 | 2.31e-07 | Pass |
| X3 | -7.60 | -9.17 to -6.46 | 0 | 0 | 1 | Fail |
| X4 | -0.44 | -1.67 to 0.73 | 15 | 1 | 1 | Fail |
| X5 | -6.77 | -8.12 to -5.94 | 0 | 0 | 1 | Fail |
| Y2 | -2.49 | -5.07 to -0.01 | 11 | 2 | 1 | Fail |
| Y3 | 31.47 | 28.03 to 34.79 | 30 | 0 | 1.02e-08 | Pass |
| Y4 | 4.88 | 4.31 to 5.43 | 30 | 0 | 1.02e-08 | Fail |

#### Replication family

| Test | Mean | 95% interval | Wins | Ties | Adjusted p | Criterion |
|---|---:|---:|---:|---:|---:|---|
| U3 | 40.65 | 37.96 to 43.37 | 30 | 0 | 1.86e-09 | Pass |
| V1 | -50.00 | -50.00 to -50.00 | 0 | 0 | 1 | Fail |
