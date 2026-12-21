# Series 06 • prospective internal replication and stress tests

21 December 2026. Z0 selection and endpoints in REPLICATION.md apply. Fresh generator, trial controller, scoring and analysis. Reuse the Series 01 policy and alignment files verbatim from 25d24a70f5e82631a6d82cbbbadc49b0579f7fa2. This tests repeatability conditional on that learner and its strong visual invariance. Linux CPU, Python 3.12.16 and NumPy 2.3.5, one BLAS thread per worker.

## Schedule and policies

Pilot 20001 alone then 20002–5, 50k decisions per arm, familiar only. Advance if at least four of five primary pairs beat both shuffle and silence by .10 or more on familiar images. If unsuccessful retain results and diagnose first. Confirmation 20101–30, 200k decisions in each of five arms. Never remove failures. Stop for integrity faults. Record manifests before confirmation. Freeze all policies before held-out evaluation. No stopping on effects.

Role-specific spawned processes, independent NumPy streams [lineage,5 or 6]. Matched streams across treatments. Salts 1 for split permutations, 2 for target sampling, 3 for tray order, 4 for private image addresses. 8 by 8 patterns and silhouettes in independent 12 by 12 views, offsets 1 to 3, half shear −1 to 1 and light .85 to 1.08. All nuisance choices give identical features after thresholding and aligning each occupied half. Verify every geometry at both lighting extremes. Train on cached invariant features. Randomize all 64 positions, including held-out distractors. Learners see only their own observation, the legal channel and final binary reward. Cache addresses index features within the receiver. No supervised or external information enters policy optimization.

Use 72 features, 32 tanh units, 32 by 32 recurrence, private 4 by 32 token tables, sender output 32 by 4, listener dot products. Independent normal initialization scaled by inverse square root of fan-in. Softmax sampling and local REINFORCE, batches 100, norm cap 1, baseline starts zero and retains .95, Adam ascent .003, .9/.999, epsilon 1e-8, no entropy bonus. Flat arm uses a single 32 by 64 output encoded in base four. Silent trains only a receiver on 000. Primary sends three quaternary decisions. Also retain its halfway weights.

## Z1

64 renderings per target per stratum, full fresh independent candidate renders. First argmax, no updates. Evaluation salts 20 familiar and 40 held out, plus 0 for trial permutation, 1 for trays, 2 for sender renders, 3 for tray renders, 4 for packet shuffling and 5 for random choices. Shuffle within stratum, allowing accidental matches. Record 000 deletion. Primary contrasts as in REPLICATION.md. Nearest familiar aligned image uses squared distance with lowest-index tie, then the frozen packet. Frequency chooses most frequent training referent given the sampled packet, global training mode if absent, then nearest tray image. Use only familiar labels. Require exact agreement on decisions and rewards, statistics within 1e-12. Preserve failed attempts.

Two-test Holm .05. Bootstrap salts 20901 U3 and 20902 V1, 10k samples. With 30 non-tied pairs 21 wins suffice at the first .025 cutoff, giving over 99% power at .9 win probability for that criterion alone. Also require .10 mean and positive lower limit.

## Z2 and Z3

Descriptive only. Attack the communication interpretation with an unrestricted packet table fitted on greedy familiar examples, a separate sampled frequency decoder, nearest retrieval, and Laplace-smoothed unigram and adjacent conditional bigram models by referent (uniform prior). Test support-only constant guesses and a position-only predictor fitted to training target positions. Also test a no-packet observer given split membership and one visual attribute, as an analytic ceiling. Lookup, retrieval and local observers may exploit privileged familiar supervision. Restrict sampled estimators to the same 200k records, report storage, order effects and input differences. Do not select or refit from confirmations.

Score intact, shuffled and silent comparisons for flat architecture, halfway compute, six binary steps with the same six-bit budget, and a 3 to 1 training frequency tilt toward the first four silhouettes. Binary uses two output columns and only the first two token embeddings. Additional recurrence costs and flat head sizes differ. All use the original uniform evaluation distribution. The silent reference is the standard full-budget arm for all variants. Treat mean familiar gain below .10 as loss of the target effect in a sensitivity check, no extra significance tests. Report held-out accuracy and all individual scores.

## Confirmation freeze

Five pilot pairs cleared feasibility with familiar gains from .248 to .375. The initial evaluation attempted an unused recurrent transition after the flat sender's sole categorical action. The index error stopped the scorer before saving any evaluations. Skip that transition. No training change or pilot replacement. 25 arms took roughly 1–10 seconds each at 50k, 4.8 MiB including evaluation. Allow 10–20 minutes and 125 MiB for 150 confirmation arms plus scoring at four concurrent lineages. Freeze all splits in splits.json. Store the training archive hashes before confirmatory scoring.
