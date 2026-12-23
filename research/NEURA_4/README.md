# NEURA v4 • Fast reconstruction pilot

All five pairs cleared all four exploratory screens frozen at 28cb13c. The scoring implementation and weight hashes were locked at c609247 before unseen evaluation. The result supports useful, partly editable signals on a structured reconstruction problem. It does not establish language or grammar.

| Measure | Result | Comparison |
|---|---:|---:|
| Familiar property accuracy | 82.43% | 12.65% shuffled |
| Unseen property accuracy | 81.92% | 12.55% shuffled |
| All four unseen properties correct | 36.68% | 2.13% nearest familiar replay |
| Selective symbol edits | 39.68% | 1.86% random |
| Fresh listener unseen property accuracy after 10k trials | 80.21% | 12.97% reassigned |

Exact familiar accuracy was 38.27%. Across 5,120 held-out cases, all four properties were correct 1,878 times. Individual pair exact rates ranged from 29.79% to 44.14%. Nearest replay is a specific weak baseline with ties resolved by index. The stronger v3 comparisons remain separate.

In C, first choose a desired change to one predicted property. A rule fitted only on familiar examples chooses one position and symbol per requested property and value. Success requires the new value and preservation of the other three predictions. Prior errors can be preserved. Requiring a completely correct original as well gives 16.24% across all attempts. In D the new listeners began at 12.45% property accuracy. Only the listener learns. After practice exact accuracy was 33.34%. Reassignment breaks the training association with the original code, so this control cannot establish a learning speed advantage over arbitrary stable codes.

Exploratory audit after scoring. Among 1,200 held-out cases with packets absent from the familiar greedy table, 896 were exactly correct. Only 22 cases used packets absent from all sampled training traffic, and 19 of those were correct. Most messages had appeared during exploration. Distinguish new objects from entirely new signals.

The task supplies separate property inputs and outputs, additive logits and partial credit. No particular symbol is assigned to any property. Both learners run in one process with distinct parameters and random streams. This differs substantially from v3 image selection. Results are descriptive across five pairs. Training used 500,000 joint decisions plus 100,000 listener adaptation decisions. No larger sweep was launched.

## Replay

From this directory use Python 3.12.16 and NumPy 2.3.5 with one BLAS thread. Keep the sibling NEURA_Y/roles.py. Run python pilot.py, python measure.py and python audit.py in order. With archived data the scripts compare arrays to the saved copies. Other numerical environments can diverge during optimization. The archive stores targets, four message symbols, four motor decisions and number correct per interaction, plus policy weights and evaluation arrays. The SHA-256 lock applies to the original five training files.

[Matched comparison of property banks, synthetic text and images](INPUTS.md)

[30-pair reward comparison and listener crossover](REWARD-RESULTS.md)

### CPU replay note

The original v4 evidence uses the SkylakeX OpenBLAS kernel. Set OPENBLAS_CORETYPE=SkylakeX on compatible AVX-512 machines before retraining. A different CPU kernel changed floating-point rounding and sampled training trajectories in CI. The Haswell reference in haswell.json records a separate rerun of the pilot and first matched seed. It is excluded from all primary statistics. CI always checks the full paired analysis and Haswell fixture, and also checks the original training fixture on AVX-512 runners.

[Human-written English source identification pilot](NATURAL.md)

[Same-book continuation selection](CONTINUATION.md)

[Sequential memory and scrambled word order](SEQUENCE.md)

[Same-word role reversals and single-noun controls](REVERSAL.md)

[Persistent 16-agent society and communication tests](SOCIETY.md)

## Social learning after the pilot

| Stage | What changed | Evidence |
|---|---|---|
| [Dialogue](DIALOGUE.md) | Agents learned to request a resource through symbols. Scouts inferred the need in 94.82% of trials. | [Results](dialogue.json) |
| [Optional communication](SPONTANEOUS.md) | Reply choices fell from 97.64% with requester incentives to 22.37% with individual incentives across paired conditions. | [Results](contact.json) · [Partner counts](partners.json) |
| [Reciprocity](RECIPROCITY.md) | Private histories affected reply choices. Net payoff under delayed individual rewards remained below silence. | [Results](reciprocity.json) · [Memory probe](diagnostic.json) |
| [Refusal or congestion](REFUSAL.md) | Twelve populations. With separate inputs, agents withheld replies after misses but did not reward help. No arm beat silence. | [Results](refusal.json) |
| [Norms](NORMS.md) | Agents could copy better-paid peers. With memory, replies were sustained and beat silence in all 12 populations. Emergence from naive starts was not assured. | [Results](norms.json) · [Tests](norms_summary.json) |
| [Origin](ORIGIN.md) | Reduced model, language from zero, no cooperative rewards. All 24 populations beat silence. Memory was not needed to invent the language but kept it in use. | [Results](origin.json) · [Tests](origin_summary.json) |
| [Honesty](HONESTY.md) | Agents may answer falsely. Remembering who answered sustained talk but selected for lying to rivals. Remembering whose answers were true reduced lies and raised payoff. | [Results](honesty.json) · [Tests](honesty_summary.json) |
| [Checking](CHECKING.md) | Checking costs and errors. Agents largely stopped checking once it cost something. A rise in lying was suggestive, not confirmed. The honesty result replicated. | [Results](checking.json) · [Tests](checking_summary.json) |
| [Public good](PUBLIC_GOOD.md) | Fixed partners, 48 populations. Errors and costs in checking raise lying, confirmed. No payoff gain from compulsory checking was detected. | [Results](public_good.json) · [Tests](public_good_summary.json) |
| [Prior art](PRIOR_ART.md) | Most mechanisms are already known. The separation of invention, use and honesty by what agents remember has close prior work but no direct match found. | [Map](PRIOR_ART.md) |

The three populations share a sequence of checkpoints. Dialogue continues the pilot. Optional communication branches from dialogue. Reciprocity continues only the individual-reward branches. These experiments retain the learned signaling networks and a designed request/reply protocol. They provide no demonstration of general language or deliberate repayment.

### Run from this directory

Use Python 3.12.16 and NumPy 2.3.5 for the reference environment. The [pipeline](society_pipeline.py) checks tracked inputs against the [SHA-256 manifest](society_manifest.json). Use a checkout with LF line endings. Keep assertions enabled.

```sh
python society_pipeline.py --smoke
```

This short synthetic test exercises every stage in a temporary directory. It needs no external data.

For full verification choose one of the following commands. The first takes the original evidence archive supplied separately to the project owner. It validates the ZIP and extracts only recorded data files into temporary storage. The second trains from seeds and keeps the new outputs in a fresh directory. Both replay evaluations and compare all seven generated JSON summaries with the recorded hashes. A full rebuild can diverge across numerical environments.

```sh
python society_pipeline.py --archive /path/to/NEURA-v4-Reciprocity.zip
python society_pipeline.py --rebuild /path/to/new-output
```

## Trained weights

This branch includes all 21 social experiment checkpoints. From this directory run

```sh
python restore_weights.py
```

The [restore script](restore_weights.py) joins the three base networks from numbered binary parts, checks all 21 SHA-256 digests and runs one in-memory step from each checkpoint. It leaves existing weights intact. No archive or retraining is required. Later stages depend on the earlier weights.

| Directory | Checkpoints | Day |
|---|---:|---:|
| [Society](society_data/) | 3 | 12,000 |
| [Dialogue](dialogue_data/) | 3 | 27,000 |
| [Optional communication](contact_data/) | 6 | 33,000 |
| [Reciprocity](reciprocity_data/) | 9 | 41,000 |

To load a trained reciprocity population after restoration, use the following from the same directory.

```python
import reciprocity as experiment
seed, arm = 40701, "delayed"
world = experiment.resume(seed)
world.update(experiment.load(experiment.ROOT / f"{seed}-{arm}" / "state.npz"))
```

Raw trajectories and ZIP archives remain external. Use the archive or rebuild command above for full trajectory checks. The original stage reports describe how to run with those logs present.
