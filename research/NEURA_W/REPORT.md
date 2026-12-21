# NEURA v3 • Campaign W • 21 December 2026

**The signals carry useful information about direction and time. The joint criterion for role binding failed.** W3 passed its provisional edit test. W2 missed both the required mean advantage and the adjusted significance threshold. The original evidence ladder requires both. Results concern this finite visual game. They do not establish grammatical word order.

## W0 and W1

Five glyphs, four pulse paths, 80 directed events. Each lineage has 40 training and 40 held-out events. Both participants occur with every action in both splits. All 2,880 variants passed independent pixel decoding and reversal checks. The fixed front end pools left and right, locates the pulse and preserves time. These strong perceptual biases make 64 renders repeated nuisance checks, not independent samples. Each agent has its own parameters, action sampler and reward update. One three-symbol quaternary packet per decision. Cached images are gathered using private addresses. No labels enter learning.

Five pilot pairs scored 96.34% familiar versus 16.30% shuffled. The familiar four options include one pure reversal, one different action and one changed participant. An unrestricted comparison across the set can identify the central item. The implemented listener scores candidates individually. Familiar accuracy (96.87% in confirmation) is descriptive only. W2 uses a different, symmetric set. No records excluded. A missing import was repaired before any pilot sampling.

## W2 and W3

For the primary test the four options show the same dyad in both directions and with two actions. Each is equally often correct. A role-blind oracle knows the action and has two indistinguishable directions. No-message chance is 25%. All 30 pairs were scored on 2,560 trials each. Reported intervals resample paired lineages. Holm adjustment covers the original eleven tests with six remaining p values set to one.

| Held-out condition | Accuracy |
|---|---:|
| Original | 95.25% |
| Separately trained sorted-message listener | 89.08% |
| Role-blind oracle | 50.00% |
| Shuffled packets | 24.82% |

W2 mean gain over the stronger control was 6.17 percentage points (95% interval 1.67–10.92, 18 wins and 3 ties, adjusted p = .549). Sorted packets also reduce effective capacity to 20 multisets. A difference would not by itself identify syntax.

Each observer searched 82,944 fixed permutations and symbol substitutions using familiar messages only. The tables were locked before held-out scoring. A second exhaustive bit-set implementation reproduced all selected mappings. These are observer interventions, not edits invented by the agents.

| Intervention | Original correct, message changed and reversed target chosen |
|---|---:|
| Learned reversal | 64.33% |
| Matched random edits | 23.48% |
| Packet read backwards | 18.25% |
| Re-encode reversed video | 90.83% |

W3 had 49,408 successes in 76,800 attempts and 94.92% edit coverage. Mean gain over the stronger random or backwards-packet control per lineage was 35.51 points (95% interval 28.28–42.92, 29 wins, adjusted p = 2.89e-7). The video diagnostic directly gives the sender the desired event. The learned edit does not beat that diagnostic. The protocol treated playback as reversing the transmitted packet for the primary comparison.

## W4 and W5

A separate population received two segmented events, each followed by a blank frame. The two options always had the same inventory and identical final pixels. Pilot familiar accuracy reached 100% versus 49.98% shuffled. In 30 fresh lineages, all 780 held-out event pairs in both orders with both correct positions gave 93,600 trials. Accuracy was 95.81% versus 50.47% shuffled and 50% with symmetric pooling. Every lineage beat shuffling. The supplied segmentation and ability to distinguish alternatives by a single position preclude a claim about sequential grammar.

Blind two-choice role comparisons with changed contrast and positions reached 99.25% versus 50.13% shuffled. Reordering candidates in a fresh process reproduced the selected events. The appearance normalization explicitly removes the tested variations.

## Diagnostic added after W2 and W3

When all 40 held-out events competed, the primary listener scored 30.25%, the sorted model 20.83%, and joint reversal success dropped to 7.25%. Chance is 2.5%. The four-choice game supplies both participant identities through its alternatives. The larger task requires selecting the dyad as well. This limits the interpretation of the primary results and motivates a stronger test before claiming reusable roles.

## Reproduction

18.5 million decisions across two five-lineage pilots and 90 confirmation training runs. Python 3.12.16 and NumPy 2.3.5, one BLAS thread per process. From the Series 03 archive root check sha256sum -c NEURA_W/SHA256SUMS. Run bash replay.sh inside NEURA_W to replay all saved arrays. A clean research checkout retrains missing models and can diverge on another numeric stack. The archive stores trial logs, final weights, observer tables, scores and regeneration code. No optimizer resume state. In-project checks include alternate forward equations, regenerated rewards, corrupted fixtures, independent intervals and edit enumeration. External replication remains open.

Protocol e573fd5, pilot 151b531, frozen scoring and time protocol 3d16bbc, results a4ab6ae. No merging or release.
