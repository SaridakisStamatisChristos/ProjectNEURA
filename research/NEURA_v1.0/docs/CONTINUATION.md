# Durable continuation — Campaign J: causal and external qualification

Recover v1.0, validate SHA256SUMS, inspect main and pilot provenance, read specification/report/verification and checkpoint, then run `python verify.py` and `python verify_extended.py`. Preserve the 85 main segments and 50 pilot runs, and do not count dependent warm starts or repeated pilot seeds as independent replicates.

Priority J1: pre-register factorization success criterion, seed sets, compute budget, and multiple stratified held-out split families; use at least 30 independent seeds per condition with fixed settings. Separate random-split failures from modular split effects and test multiple training budgets.

J2: matched factorial design, reward-only opaque input vs reward-only factorized input, independently trained no-channel/random/fixed baseline, balanced task rewards, multiple alphabets and lengths. Add environment-level scalar-only API and separate process isolation; validate timing and message size channels.

J3: independent implementation of REINFORCE training (e.g. NumPy or JAX), separate external execution/provenance if available, audit the exact codebook factorizations. Test whether convergence remains under label permutations, attribute permutation, seeds, initialization and network changes.

J4: expand to real relational state graphs, variable-length autoregressive messages with stop/length cost, incremental new attributes and novel atom acquisition, bidirectional games. Do not preassign semantics. Test structural grammar beyond fixed slots.

J5: Gamma with alternate architecture, independent feedback schedule, cross-play and multiple independent fresh learners, population dynamics. Match noisy bit budgets for continuous/discrete channels. Run balanced genuinely novel tasks under split-independent evaluation.

J6: broader current literature and novelty comparison; conduct formal proof only for well-defined mathematical statements. Produce cumulative v1.1 ZIP with negative results, code, seeds, raw logs, models, figures, evidence ledger, and updated checkpoint. Do not present v1.0 as a full language or a novel phenomenon.
