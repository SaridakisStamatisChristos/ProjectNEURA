# V4 observation test

Before training, fix seeds 40301–40330, the pilot split, partial reward, 100,000 joint decisions per condition and no adaptation. Compare the original property banks with two synthetic views of the same four values.

* Pixels show four overlapping lines (row, column and two wrapped diagonals) on one 8×8 grayscale image.
* Text joins four invented three-letter words in scrambled order without spaces. Use counts of adjacent character pairs over eight letters, including across boundaries. Generate a fixed vocabulary and order per object independently of the split. Check for collisions before training.
* Both views use 64 inputs scaled to norm two, matching the original input norm. Neither receives a property ID as a separate feature. Keep the listener, channel and reward fixed.

Primary outcome is exact reconstruction on all 1,024 held-out combinations versus shuffling packets within that set. Report paired seed bootstrap intervals, individual property accuracy and familiar accuracy. Also check text with another word order. This is a test of input representations. The synthetic words already carry meanings and both renderers encode structure. Only the communication protocol is learned.

## Results across 30 matched seeds

| Sender input | Familiar exact | Unseen exact | Shuffled exact | Unseen property | Exact gain in points (95% interval) | Seeds above shuffle |
|---|---:|---:|---:|---:|---:|---:|
| Property banks | 38.99% | 37.45% | 0.052% | 81.92% | 37.40 (34.69 to 40.19) | 30/30 |
| Character pairs | 17.86% | 16.66% | 0.033% | 70.28% | 16.63 (14.84 to 18.66) | 30/30 |
| Pixels | 8.55% | 8.16% | 0.026% | 63.88% | 8.14 (7.29 to 8.96) | 30/30 |

Reversing word order gave 16.64% exact and 70.32% property accuracy on unseen combinations. Each condition covers 30,720 held-out predictions after three million training decisions. Exact means all four properties correct.

The agents learned useful messages with both new inputs. Character pairs performed better here. The text generator supplies stable words for individual values, while lines overlap in the image. This comparison cannot establish a general advantage for text, autonomous concept discovery or grammar.

[Seed results](inputs.json) · [Experiment](inputs.py) · [Checks](test_inputs.py)

## Implementation and replay

The text alphabet has eight characters. Each of the 32 values gets a distinct string sampled without replacement. We tried consecutive generator keys starting at (40300, 1) before training. Key (40300, 17) was the first with 4,096 distinct count vectors in each order. The second test reverses the order of the four words, keeping spelling intact. No tokenizer, pretrained embeddings or natural-language corpus are involved. Character pairs within a word survive reversal of word order, so robustness alone cannot demonstrate syntax.

The sender is linear with 64 × 32 weights for either new view and 32 × 32 for the original banks. The listener always receives only four learned symbols. Each seed shares the data split, training examples and initial listener across conditions. The two 64-input senders also start with identical weights. We use 20,000 paired seed resamples for percentile intervals. Uncertainty covers training and split randomness for one renderer and one vocabulary.

Run from research/NEURA_4 with Python 3.12.16 and NumPy 2.3.5. Keep the sibling NEURA_Y/roles.py. Training can diverge across BLAS kernels. Use a fresh directory without inputs.json or observations for a separate numerical run.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python test_inputs.py
python inputs.py --replay  # score archived observations and compare with inputs.json
python inputs.py           # retrain and compare if evidence is present
```

Each observations file contains the final sender A, listener B and 100,000 log rows. Each row gives the four target values, four sent symbols, four listener choices and count correct. The renderer regenerates the observed input from the target.
