# Campaign R — matched finite channels

[Protocol](PROTOCOL.md) frozen at 5f948d625fc76d9669bab81741450e6b9ae25880, [implementation](https://github.com/SaridakisStamatisChristos/ProjectNEURA/commit/0a692a913e5f8406770886b91593540df9133eaa), [qualification](https://github.com/SaridakisStamatisChristos/ProjectNEURA/actions/runs/50657521517). Five pilots followed by twenty locked paired confirmations. No exclusions. An initial R3 pilot stopped at a list versus array method mismatch in the verifier. The [failure](attempts/first.log) is retained. Using the built-in minimum fixed the verifier and the same seeds were rerun without changing the protocol.

## Decisions

None of the four primary hypotheses met the joint threshold. Effects are paired seed means with 95% percentile bootstrap intervals. R1–3 are relative reductions in mean squared error (MSE), positive favors the candidate. R4 is an absolute accuracy difference. The better pure comparator is chosen separately per seed, a stringent retrospective reference rather than a deployable policy.

| Gate | Comparison | Effect and interval | Wins | Holm p |
|---|---|---|---|---|
| R1 | Half hybrid vs better pure at 8 bits | −9.44% [−16.79, −2.85] | 6/20 | 1 |
| R2 | Development-selected vs half hybrid | +5.97% [0.61, 11.60] | 13/20 | .5264 |
| R3 | Selected redundancy vs extended Hamming at 12% flips | −8.48% [−14.07, −3.38] | 5/20 | 1 |
| R4 | Hybrid vs better pure on unseen shape | −0.79 pp [−1.29, −0.28] | 6/20 | 1 |

The R2 interval estimates mean gain while the sign test evaluates consistency of wins. The latter missed the corrected threshold. The one-sided tests do not establish reverse superiority. [Tests](results/tests.json) · [Lineages](results/lineage.json) · [Means](results/means.json).

## R0 and R1

All 69,904 words passed round-trip tests. Packets form a continuous MSB-first bitstream with four states per two-bit slot. No implicit byte padding or analog side channel. The fixed sign benchmark uses two signs per slot. Categorical and latent slots use the same local two-dimensional projection, respectively fitting four centroids or a principal axis followed by four scalar levels. Raw values beyond ±2 training standard deviations saturate. No manual slot meaning. Sender preprocessing uses unsupervised fits, receivers use supervised ridge. The scalar projection without quantization is a diagnostic only.

| Bits | Categorical | Quantized latent | Half hybrid | Fixed signs |
|---:|---:|---:|---:|---:|
| 4 | .22012 | .22437 | .22425 | .27111 |
| 8 | .14877 | .13381 | .14167 | .19980 |
| 12 | .10872 | .09430 | .10427 | .16052 |
| 16 | .09094 | .07743 | .08637 | .13868 |

Clean O4 sensor MSE. Silence .44065. The 8-bit hybrid achieved 81.76% coupling sign accuracy, Brier .12386 and ten-bin calibration error .12645. Its observed entropy was 5.017 bits, while transmission still cost eight. Deterministic empirical input-message MI equals empirical message entropy over the finite panel. Sparse plug-in estimates can underestimate population entropy. At eight bits categorical, latent and half hybrid readouts have 119, 35 and 77 coefficients. Their compute differs. R4 also evaluates equal-width one-hot readouts.

## R2 and R3

Development selection spent 2.8 bits on categorical slots on average. Joint MSE .13290 rose to .28200 without categorical features and .35105 without latent features. Cyclic substitutions gave .44622 and .70586. Retraining the receiver after removing those features gave .18724 and .30001. These ablations measure component use in the chosen models. They do not demonstrate disentanglement or a general advantage over a pure channel.

| Eight transmitted bits | Clean | 4% flips | 12% flips | Two-bit burst | Two known erasures |
|---|---:|---:|---:|---:|---:|
| Plain | .14167 | .21746 | .35423 | .52112 | .28275 |
| Repetition | .22425 | .29414 | .42261 | .63775 | .22425 |
| Extended Hamming | .22425 | .24739 | .36019 | .75973 | .22425 |
| Selected table | .22425 | .26675 | .38918 | .69334 | .25138 |

Plain carries eight payload bits, protected arms carry four. The table learner minimizes expected training distortion over 64 random injective tables. All protected arms use minimum Hamming distance and the smallest payload on ties. For clean versus flips or burst, plain alone lies on the observed mean Pareto frontier. For clean versus known erasures, plain and the tied repetition and Hamming arms remain. Plain zeroes features for affected slots. Known positions are supplied by the erasure channel. Uniform-payload exact maximum-likelihood success and conditional-mean distortion under the empirical training prior are reported separately in the means.

## R4 and R5

At 380 examples the fresh hybrid receiver got 45.18% assignment accuracy on N0 held-out shapes. Exact type plus all 108 assignment outputs scored zero for every primary channel. Prefix counts and first-token features lose structure. The fixed N0 split measures codec variation, not independent task sampling. On O4 at 128 examples, downstream hybrid classification reached 75.98% clean and 89.69% on the stronger coupling shift. The shift can make sign classification easier. These are separate task-specific senders with fresh readouts. No cross-domain language claim.

The independent decoder reconstructed packed slots and replayed all reports from retained states. Separate audits checked calibration, encoder assignments, masks, statistics and rejection of four altered wires. Clean replay matched the stored wire hashes. Python 3.12.16 and NumPy 2.3.5, one OpenBLAS thread. The successful local experiment including checks used 9.56 CPU seconds and 106,980 KiB peak RSS, excluding N0 regeneration and separate replays. [Profile](results/profile.json). This is internal reproducibility.

## Replay and archive

Run `bash replay.sh` here in the research checkout. For persistent results generate the N0 dataset with `python ../NEURA_N/n0_environment.py data`, then use `OPENBLAS_NUM_THREADS=1 python run.py fresh data/dataset.json`. Append `--verify` to replay the stored states, then run `python audit.py fresh`. The private archive includes the generated N0 dataset and local copies of the N0 and O4 dependencies. For standalone execution unpack the ZIP and run from NEURA_R, keeping its sibling directories in place.

Each NPZ indexes a single seed. O rows are train, development, test and shift in consecutive blocks of 128. N_order indexes N0 records. N_split identifies their evaluation strata. Keys bK denote K slots, alloc masks use bit j for categorical slot j. O and N transfer metrics use arm, width flag, example count and noise flag. Ordered row index is event order, one forward message and no feedback. Codes ending in wire are clean except explicit substitution trials. Noisy and recv arrays are received buffers. Noise arrays store bit masks, including missing positions. Slots are ordered high to low. Seed streams 51, 63 and 64 generate projections, errors and candidate tables. The reconstruction sender sees only sensors and N0 sees observation tokens. Scoring targets, splits and query metadata remain local. The lineage file hashes unpacked archive wire buffers by key and the archive manifest hashes the full files.
