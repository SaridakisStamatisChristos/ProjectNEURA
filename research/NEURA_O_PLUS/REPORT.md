# O+ communication necessity and transfer

All eight supplemental gates executed locally. This leaves 18/48 original gates verified. [Protocol](PROTOCOL.md) frozen in 9c9016db404436a820261ee4e8a5e72c780301d0 before pilot. No tuning or exclusions. Python 3.12.16 and NumPy 2.3.5, single-threaded OpenBLAS. Five pilot and twenty confirmation lineages, nine fits per lineage. Twenty fresh local replications. See [pilot](results/pilot.json), [confirmation](results/confirm.json), [replication](results/replication.json) and [paired statistics](results/tests.json).

| Gate | Confirmation result | Status |
|---|---|---|
| O+0 | For a fixed mask, each symbol can identify at most one answer. Four equally likely answers give min(K,4)/4. Enumeration attains the bound. | Verified for this balanced channel |
| O+1 | Four tokens 92.5% vs silence 25%, gain 67.5 pp [62.5,72.5] | Supported |
| O+2 | K=1,2,4,8 achieved 25%,50%,92.5%,100%. Ceiling gaps 0,0,7.5,0 pp. K4 minus K2 42.5 pp [37.5,47.5] | Supported |
| O+3 | Cyclic substitution 1.25%, deletion 25%, shuffle 24.56%. Intact minus cyclic 91.25 pp [83.75,97.5] | Supported |
| O+4 | Nuisance 24.96%, gain 67.54 pp [62.75,72.13] | Supported |
| O+5 | With pair 11 absent from training all budgets scored 0% on it. K4 seen pairs 91.67%. New pair minus uniform guess −25 pp [−25,−25] | Unsupported |
| O+6 | Retry utility .78484 vs never .52813 and always .775. Gain over never .25672 [.23469,.27687]. Requests 93.44%, residual error on corrupted messages 7.5% | Supported vs never only |
| O+7 | Separate local discrete optimizer 100% vs 25% silence, gain 75 pp [75,75] | Supported with sign bias |

Intervals are paired 95% bootstrap intervals. Holm-adjusted sign-test p = 0.000006676 for the six positive contrasts and 1 for O+5. These are seed-level comparisons in a designed game. No external qualification.

## Interpretation

The O3 direction carried through O4 predicts a useful distinction in a complementary-information task. The sender has no mask, and receiver decisions use only the token and mask. All masks are crossed with each example. Silence deletes the message by fixing token zero. K4 underperformed the informed bound despite sufficient capacity. O2 remains negative in its original setting.

The receiver has a separate categorical table for each mask. Holding out pair 11 removes one correct action per mask from training entirely. A failed transfer here cannot isolate sender compositionality from receiver inability to learn the missing action. A future test should hold out combinations while preserving every component action in training. The repair policy usually retransmits. The comparison with always retry is descriptive and the high request rate provides weak evidence for selective clarification. The sign-based replication enumerates codes with a built-in partition. It does not independently reproduce gradient training or demonstrate productive grammar.

## Replay

From this directory install numpy==2.3.5 under Python 3.12 and run `bash replay.sh`. This reconstructs O3 and O4 offline and compares all five JSON reports after scalar verification. For persistent states run `python run.py PATH_TO_O4 NEW_DIRECTORY` then `python verify.py PATH_TO_O4 NEW_DIRECTORY`. Original O4 arrays from artifact 16311784751 matched the reconstructed input arrays. The private evidence ZIP includes the 45 state files, terminal parameters, observations or replication cells, reports, replay log, source and checksums. No intermediate optimizer trajectories were retained.
