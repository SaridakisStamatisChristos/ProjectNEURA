# O+ protocol v1 — supplemental, before P0

Frozen before pilot. No changes to the 48-gate denominator. CPU NumPy. O3 and O4 frozen on the research branch. Use O4 dir_learned (normalized O3 cross-response sum) and dir_nuisance. Pilot 7401–7405 then confirmation 7411–7430. Replication 7511–7530 (fresh O3 fits on seeds 7611–7630). Do not select or drop seeds. No tuning. Save terminal states, trials and per-seed scores.

## Game and bounds

Two independent instances of the O3 sensor model per example. Couplings have independent signs and magnitudes uniform .2–.6 train and .7–.9 test. Masses low .45–.80 train and high 1–1.35 test. Gaussian noise .02, two independent standard nuisance coordinates per scene. Balance all four sign pairs with 64 examples per pair train and 128 per pair test. Cross each with every independent private receiver mask q in 0..3. Sender sees two projections only. Receiver sees q and a single categorical symbol. Score exact prediction of sign-pair index XOR q. Sign labels score outcomes only. No observation IDs, shared state or timing channel at inference.

O+0. For fixed q and shared randomness each of K messages can recover at most one of four equiprobable answers. Thus success <= min(K,4)/4, including 1/4 at silence. Randomization is a mixture. Enumerate deterministic mappings and optimal responses to show tightness for an informed oracle. This applies only to the full balanced single-use game.

O+1–5. Independently initialize linear sender and tabular mask-specific receiver with normal scale .2. Train by centralized exact expected task cross entropy over sender probabilities and all masks (model assisted). Adam .03 for 180 full batch steps, no early stopping. Hard argmax at evaluation. No prescribed wire meanings. Same initialization across matched arms. Main K=4.

1. Learned direction beats 25% silence.
2. Sweep K=1,2,4,8 with informed oracle and report ceiling deficits. Test K=4 vs K=2.
3. Replace one symbol by its cyclic successor, delete to silence, and shuffle within test, scoring frozen receiver. Test intact vs cyclic. Report confusion counts. This tests causal usage, not grammar.
4. Test frozen physical projection vs nuisance projection. Trace provenance through O4 and the O5 stress-tested lineage. O5 supplies no separate learned encoder.
5. Separately withhold pair 11 entirely in training at each K. Test unseen pair vs 25% uniform guessing at K=4, also report seen accuracy. The constant guess of the omitted pair can win, so no productivity claim from this alone.
6. Additional receiver learns one retry decision per observed token (including erasure) from training rewards by comparing mean utility. Exact mixture 50% clean, 25% flagged erasure, 25% unflagged cyclic corruption. Sender repeats clean on request at cost .15. Compare net utility vs never and report always-retry, request rates and residual corruption errors. Fixed feedback bit, forward erasure flag and up to two 2-bit tokens. Test vs never. This is constrained clarification only.
7. Independently implement the O+1 task with fresh physical fits and a separate simulator, scalar reference scoring and discrete sender/receiver optimizer using train-only quadrant cells and empirical reward maximization over all 256 mappings. Test vs silence, same sample sizes. This is local algorithmic replication with a sign inductive bias. External authorship and runtime independence remain open.

## Decisions

Seven directional paired contrasts above, confirmation only. Mean improvement >= .05, lower two-sided percentile paired bootstrap 95% bound >0 (10,000 resamples, generator 991, in gate order) and Holm-adjusted one-sided exact sign test <=.05, omit ties only in sign test. Raw pilot descriptive. Keep negative outcomes. Verify scalar replay, mask isolation, budgets, ablations, decisions and exact bound independently. Report deviations. No merge or release.
