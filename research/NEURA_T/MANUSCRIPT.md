# What eight paired examples buy in a finite communication game

**Project NEURA • Internal research manuscript • 20 December 2026**

## Abstract

We asked whether five families of agents could use one another’s private symbols without training together, and whether choosing examples could reduce supervision. Across 20 fresh populations, unadapted identification averaged 11.54% against a 12.50% chance baseline. Eight actively requested examples yielded 98.44% versus 68.10% from eight random examples, a paired gain of 30.34 percentage points (95% percentile interval 28.74 to 31.76). The active method requests all eight familiar objects once. The result quantifies a benefit of coverage under paid supervision. It supplies no evidence for spontaneous shared semantics. A complementary finite group calculation explains why carefully chosen anchors can suffice when the class of possible translations is known.

## Question and scope

The historical experiments include examples of exact factorization. Such results leave open whether strangers can interpret the symbols, whether the sender conveys information necessary for the task, and whether a new combination is understood. We distinguish these claims. The quantitative focus here is a prospectively specified check of S1 and S2, selected after observing Campaign S. Earlier results below provide context and do not enter the new test family.

## Methods

We froze the [T plan](PROTOCOL.md) at 6f3e72ff7e23c67175087b9b135c85f12595d86d and the [implementation](replicate.py) at cdfb38a7842c2d277adecd0a3c6c16cf49f41f82 after five pilot seeds 12101–12105. Confirmation used 12111–12130 with no exclusions. Each seed generated eight objects, the sign triples in lexicographic order. Each input coordinate received independent uniform noise within ±0.10. Training used 16 examples per object. Adaptation and evaluation used separate renderings of the same eight objects. Evaluation used 32 per object.

Each sender learned a random bijection to eight symbols. Each receiver learned to invert its own independent permutation from the eight clean local symbol inputs. The five feature maps were a 32-unit tanh layer, a recurrent tanh state over three coordinates, attention over position-dependent features, a sign-bin lookup, and directed predecessor messages on a three-node path. Hidden features were fixed. A ridge head with penalty .01 was fit by singular value decomposition. The original implementation used normal equations. Feature seeds and code permutations used separate streams. We evaluated all 20 ordered unlike-family pairs per seed.

Identity forwards the sender’s symbol. Each fitted dictionary selects the most frequent paired target symbol per source, resolving ties by the lowest target symbol and leaving unseen tokens unchanged. Active requests each object once. Passive samples eight with replacement, reusing a rendering on a repeated draw. Eight passive draws cover 8[1−(7/8)^8] ≈ 5.25 distinct objects on average. Each active example costs 9 logical bits including the request versus 6 for passive. Equal trial budgets therefore give active 72 bits and passive 48. A cost-matched causal comparison remains open. The active order is immaterial for a count dictionary.

Average accuracy across the 20 cells within a population before inference. Use one-sided exact sign tests excluding ties, Holm correction at .05 across two contrasts, a mean gain of at least five points and positive lower percentile bound. Bootstrap 10,000 population samples with replacement, NumPy seed 12300. The intervals describe uncertainty of means. Sign tests address directions. The pilot estimates were excluded. [Raw correct counts and decisions](confirm.json) support recomputation with [audit.py](audit.py).

## Results

| Contrast | Original S mean gain, pp | Fresh mean gain, pp | Fresh 95% interval, pp | Wins / non-ties | Holm p |
|---|---:|---:|---:|---:|---:|
| Identity minus chance | −0.40 | −0.96 | −1.93 to 0.11 | 5/19 | .9904 |
| Active minus passive | 29.85 | 30.34 | 28.74 to 31.76 | 20/20 | .00000191 |

The first result leaves small effects unresolved. The second meets all criteria. All 1,500 cell-level counts across both phases and three methods matched the original implementation. This comparison shares seeds and data construction and contributes no additional independent populations.

## Other evidence and negative results

| Source | Finding | Boundary |
|---|---|---|
| [A–I](../NEURA_v1.0/docs/RESEARCH_REPORT.md), [J](../NEURA_J/docs/REPORT.md) | Three exact bounded factorizations in C. J found 52.71% versus 1.25% on modular held-out tasks with structured versus opaque inputs. | Observation design changes the task. |
| [K](../NEURA_K/docs/REPORT.md), [L](../NEURA_L/docs/REPORT.md) | Selected supervised lineages transmitted conventions, while exact held-out relational graph reconstruction failed in K. | Binary edge decisions in L are a different target. |
| [M](../NEURA_M/evidence_ledger.json) | M1 benefits under a correctly specified family. M2–M4 failed their primary criteria. M5 matched only eight of nine published rounded values. | Excluding zero was exploratory. |
| [N](../NEURA_N/CAMPAIGN_N_QUALIFICATION.md) | No qualifying productive grammar. | N5 replay and engineered controls succeeded. Its negative outcome refers to the scientific claim. |
| [O](../NEURA_M/evidence_ledger.json), [O+](../NEURA_O_PLUS/REPORT.md) | O1 and O2 failed their joint tests. O3–O5 supported bounded prediction, transfer and stress comparisons. O+ achieved 92.5% with four tokens versus 25% with silence and 0% on the withheld pair. | Distinct games and splits. O+ does not overturn O2. |
| [P](../NEURA_P/REPORT.md), [Q](../NEURA_Q/REPORT.md) | P3 gained 62.50 points with prescribed slot alignment. Q3 gained 65.83 points under teaching. Q2 gained 4.64 points and missed the minimum. | Engineered alignment and explicit feedback. |
| [R](../NEURA_R/REPORT.md) | No qualifying hybrid gain. R2 reduced error 5.97% with adjusted p=.5264. | Positive mean alone was insufficient. |
| [S](../NEURA_S/REPORT.md) | Merging adjacent pairs reduced active accuracy to 49.87%. Moderate noise allowed 83.64% joint success. Severe noise reduced it to 12.78%. | The rejection rule admitted all overlapping unknowns under moderate noise. |

## Interpretation

Under a uniform prior on bijections, balanced unpaired histograms give identical observations for all 8! translations. Any fixed guess has probability 1/8 of being correct. Conversely, in the separate three-coordinate, four-symbol product action, four well-chosen paired anchors determine a translation. The entropy-greedy rule succeeds for every pool of at least 49 states, but can fail for 48. [Proof and counterexample](MATH.md). This restricted family differs from the eight arbitrary symbols in the experiment. No four-query guarantee follows for that experiment.

The [literature comparison](PRIOR_ART.md) identifies established work on determining sets, greedy bases and learned translation. We make no priority claim. Future experiments should equalize bit budgets, sample new renderings on repeated passive draws, remove supplied object IDs and test novel referents. These proposals are exploratory.

## Reproducibility and independence

The [reproduction guide](REPRODUCE.md) and [evidence index](EVIDENCE.md) distinguish archived observations from fresh computation. Two operating systems reproduced the T results with the same code and NumPy dependency. A separate team has yet to implement the protocol independently. This manuscript is an internal candidate with no external certification or license change.
