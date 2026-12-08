# Project NEURA — Campaign K scientific report

## Abstract
We extended the historical emergent communication study into larger relational environments, new-attribute adaptation, bidirectional signaling, paired population turnover, and equal-capacity noisy channels. The strongest positive result was preservation of selected previously emerged compositional codes across three generations of reward-only replacement and four of supervised transmission. Under the paired state-shuffling intervention, codes with identical initial 6-bit capacity, alphabet, entropy and cardinality transmitted far less successfully when the state–message relationship was randomized. The larger reward-only graph and bidirectional tasks exposed important negative results. A quantized scalar latent channel performed better than a categorical channel in clean training, but its tested noisy-training estimator performed much worse. Independent implementations agreed on local gradients and optimizer updates but diverged during free-running training. All evidence is bounded to these computational experiments; the general phenomenon has prior art.

## K1: implementation agreement and numerical sensitivity
Three float64 common-randomness tapes, 900 steps each, produced 43,200 array-level gradient/Adam comparisons and 288 scalar finite differences with the local rebased oracle. Maximum absolute gradient error 3.47e-17, optimizer parameter error 4.60e-15, finite-difference error 3.59e-12. These are local equivalence checks, not independent trajectories. In the free-running experiment the NumPy reference exactly reproduced its rebased reference trajectory, while PyTorch first exceeded maximum parameter difference 1e-9 at steps 205, 207, 186 and first differed in sampled actions at 263, 317, 298. Final maximum parameter differences 0.807, 0.245, 0.501. Heldout accuracies NumPy vs PyTorch: 18.75% vs 25%, 56.25% vs 56.25%, 62.5% vs 62.5%. Earlier failed verification attempts are preserved. Numerical sensitivity is a measured limitation of exact trajectory claims, not evidence that the gradient equations are wrong.

## K2: expanded graphs, adaptation and dialogue
Three-node labeled directed graph environment: 1728 possible states, 392 familiar states, 120 withheld three-cycle states with known attributes, 931 new-attribute non-three-cycle states (24 per seed used in adaptation), 285 new-attribute three-cycle states. All exact rates below are means of eight seeds per condition.

| Condition after adaptation | Familiar | Withheld three-cycles | New attribute not taught | New attribute + three-cycle | Mean wire bits |
|---|---:|---:|---:|---:|---:|
| Reward-only, no length penalty | 1.18% | 0% | 0% | 0% | 19.68 |
| Reward-only, length penalty .03 | 0.67% | 0% | 0% | 0% | 6.77 |
| Gradient-assisted fixed-length control | 99.78% | 60.42% | 29.52% | 15.75% | 18 |

Before adaptation the fixed-length control reached 100% familiar, 51.04% withheld three-cycles, and zero exact new-attribute reconstruction. The adaptation examples allow partial extension to other states, not creation of a new output category. The reward-only agents did not solve the expanded task. The length penalty reduced transmitted bits but destroyed much information. Both reward-only conditions remained poor even on familiar states. In the gradient-assisted control's adapted familiar states, state-permuted messages, constant message, and random message achieved 0.096%, 0.255%, and 0.159% versus 99.78% with actual messages. The training methods, budgets and network structures differ; these are feasibility comparisons rather than matched causal estimates. No grammar was established.

### Two-way question and answer
12 seeds per alphabet, 36 runs in total; exact reward only. Beta privately selects a queried attribute, sends an arbitrary question, and receives one arbitrary answer from Alpha. Mean heldout accuracy:

| Question alphabet | Actual | Constant question | Swapped question | Random answer | Finite oracle upper bound |
|---|---:|---:|---:|---:|---:|
| 1 (no informative question) | 48.78% | 48.78% | 48.78% | 23.61% | 58.33% |
| 2 | 48.78% | 45.83% | 44.97% | 25.52% | 75% |
| 4 | 50.69% | 47.57% | 46.35% | 25.00% | 100% |

The independently enumerated one-way oracle covers all 635,376 four-message decoder codebooks on each of three finite state distributions. Full uniform-state oracle 56.25%, train-only oracle 57.64%, heldout-only oracle 58.33%. The latter is a generous bound because it may optimize directly on test states; the learned protocol may only train on familiar states. The two-question 75% bound follows from uniform pair marginals and the four possible answers; the four-question 100% bound is attainable by a fixed human mapping, not by our learned agents. No perfect learned dialogue occurred. Ablation indicates a weak question effect, not a productive question grammar. This is a useful failure of joint coordination, despite sufficient channel capacity.

## K3: paired transmission intervention
Seven selected perfect codes recovered from v1.1; four paired repetitions per source in supervised experiment, one paired repetition per source in reward-only experiment. In each pair, the shuffled initial code is a uniform random state permutation of the exact source inventory. A fresh generation sees 24 distinct teaching states; the other 40 are held out. No teacher weights are inherited.

| Generation | Supervised learned | Supervised shuffled | Reward-only learned | Reward-only shuffled |
|---|---:|---:|---:|---:|
| 1 | 95.98% | 3.39% | 93.57% | 3.21% |
| 2 | 92.86% | 5.63% | 91.43% | 1.07% |
| 3 | 88.75% | 5.27% | 83.21% | 2.50% |
| 4 | 84.38% | 5.36% | — | — |

The G4 supervised paired effect is +79.02 percentage points; descriptive source-cluster bootstrap 95% interval [75.71, 82.77] points. The G3 reward-only effect is +80.71 points, descriptive interval [69.64, 90.36]. Only seven source clusters and deliberately selected initial perfect codes; not a universal population-level estimate. Each G3 reward-only lineage learns receiver and then sender through scalar exact-task reward; the predecessor is represented by its frozen policy's code table. The original source messages are retained 94.87% on average after three reward-only generations, and 91.96% after four supervised generations. The best reward-only lineage (source modular_factor_exact seed 218, lineage seed 1200) achieves 97.5% heldout accuracy in G3, 98.44% original message retention, 63 distinct messages. It is not a perfect code. Five of 28 supervised learned lineages retain full 64-state perfect code and receiver in G4; `specimen.json` contains one selected example and all 64 original messages, predictions and heldout flags.

Cross-play contradicts universal semantics: G4 supervised same-source independent chains (excluding self) communicate 83.99% on receiver-heldout states, different source codes 3.44%; G3 reward-only different-source 3.27%. Each lineage can preserve a different arbitrary convention. This is cultural transmission within the synthetic experiment, not evidence of consciousness or a language universal.

## K4: equal finite-bit noise channel
12 seeds per arm; three categorical four-way positions vs three scalar latents quantized to four values. Six bits in both forward channels. The following are exact expected test accuracies, independently enumerating all 64 bit error words and their probabilities for every state and seed.

| Condition | p=0 | p=.01 | p=.05 | p=.10 | p=.20 |
|---|---:|---:|---:|---:|---:|
| Categorical, clean-trained | 47.40% | 44.68% | 35.09% | 25.58% | 12.89% |
| Categorical, .05-trained | 41.15% | 38.83% | 30.61% | 22.43% | 11.43% |
| Scalar quantized, clean-trained | 82.81% | 78.00% | 61.02% | 44.25% | 22.02% |
| Scalar quantized, .05-trained | 16.67% | 15.74% | 12.48% | 9.28% | 5.07% |

Clean-trained scalar quantization produced high mean Hamming topographic similarity (.915, categorical .744) and message entropy 5.866 bits (categorical 5.697). Noise-training reduced latent entropy to 4.595 and topographic similarity .617. It did not confer robustness under this training mechanism. The two forward channels share discrete capacity but have different input geometry and approximate gradient paths. This is evidence conditional on the tested estimator, not a general latent-channel superiority/inferiority claim. No proprietary model hidden states are involved.

## Evidence and scope
K computational records: 10,444,800 stored training event rows, 10,617,600 individual trajectory records if the paired free-running arms are counted separately (including computational replays); 5,376 distinct per-generation supervised teaching exposures across chains. These are not independent samples. Graph 24 trajectories, channel 48, dialogue 36, 56 supervised chains over 4 generations, 14 reward-only chains over 3 generations, 3 matched local tapes and 3 free-running implementation pairs. Model states, source data, raw message logs, evaluation output and metrics preserved.

Verification: 43,200 local array comparisons +288 finite differences; 5,847 replay/channel/metric and historical integrity checks; 964 dialogue checks; 770 additional source/cross-play/specimen/free-replay checks. Total 51,069 passing check invocations across these explicitly different categories. This does not erase the failed free-running equivalence attempts, nor the scientific negative results; these are not 51,069 independent replications. The 5,847 category includes 668 archive integrity checks (665 manifest entries, 2 CRC checks, 1 parent hash). External independent provenance remains unverified. No new theorem about language emergence, no full grammar, no claim of scientific priority.

See `PROTOCOL.md`, `QUALIFICATION.md`, `LITERATURE.md`, `results/summary.json`, `results/specimen.json` and `checkpoint.json`.
