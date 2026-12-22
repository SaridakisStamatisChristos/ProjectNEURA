# Natural English pilot

Can a listener identify the source novel of a previously unseen 64-word passage using only four learned symbols? This changes the task from four-property reconstruction to one eight-way choice. Scores cannot be compared directly to earlier v4 percentages.

Before training we set ten seeds 40401–40410 and 32,000 joint decisions each. Use 240 disjoint passages from the early 75% and 80 from the final 25% of each book after trimming front and back matter. Sample uniformly across books. Each split uses evenly spaced nonoverlapping blocks. Use counts of the 512 most frequent training words, lowercase, with no pretrained model. The sender sees counts, the listener sees the packet, and both learn from a single correct/incorrect reward. The target is a fixed book index.

Report mean held-out accuracy against shuffled packets and 12.5% chance. As a sensitivity check, remove capitalized tokens at evaluation to reduce name cues. Compare a direct multinomial naive Bayes classifier trained on the same features. This single split tests source recognition within known books. Word counts discard syntax.

## Results

The ten pairs averaged 47.22% on the same 640 unseen passages (range 40.47–57.81%). Shuffling messages gave 12.41%. All ten pairs beat their shuffled controls. Dropping capitalized tokens reduced accuracy to 37.47%. This also drops sentence-initial words, so the 9.75 point loss cannot be attributed exclusively to names. Direct naive Bayes reached 71.25% and 57.34% respectively.

Every pair scored zero on one to four books. Across 640 passages each listener guessed only four to seven distinct books. A listener can succeed here by recognizing a single book code. These results show that useful information crossed the channel. They cannot establish comprehension, vocabulary composition or grammar. The ten seeds measure training variability on a fixed sample of books and passages.

## Sources in label order

1. [Alice’s Adventures in Wonderland](https://github.com/GITenberg/Alice-s-Adventures-in-Wonderland_11/blob/7f18748e114b994d5d9454d5793581bc0b9cf9d7/11.txt)
2. [The Time Machine](https://github.com/GITenberg/The-Time-Machine_35/blob/154a5c628743bd7d35d1af0fc4bcc017f0e111e1/35.txt)
3. [The Adventures of Tom Sawyer](https://github.com/GITenberg/The-Adventures-of-Tom-Sawyer_74/blob/9b4174649064f197ca27895d98806b4a8659722b/74.txt)
4. [Treasure Island](https://github.com/GITenberg/Treasure-Island_120/blob/46f38f7b63dbda34415ce29ef5548023a8ba8dda/120.txt)
5. [Dracula](https://github.com/GITenberg/Dracula_345/blob/5216d6ea255fbf8966426a160b68251b18f16907/345.txt)
6. [Pride and Prejudice](https://github.com/GITenberg/Pride-and-Prejudice_1342/blob/81db45c9c48c592f0b77f01fc59e677ad0a5634e/1342.txt)
7. [Great Expectations](https://github.com/GITenberg/Great-Expectations_1400/blob/889db0e100928a957f469bf834c564d04065c8e6/1400.txt)
8. [The Adventures of Sherlock Holmes](https://github.com/GITenberg/The-Adventures-of-Sherlock-Holmes_1661/blob/7e5dd2703fbf503c004063e96ab7c61262375e5f/1661.txt)

Use the numbered text files above. Within the START/END markers, extract ASCII letter runs and discard the first 1,000 and final 200 tokens as an approximate trim. Some edition-specific material may remain. Each count vector is scaled to length two for the sender. Naive Bayes uses the unscaled counts with add-one smoothing. The archive contains count matrices, vocabulary, training logs and weights. Log columns give training passage index, four sent symbols, listener choice and reward. Book indices start at zero.

## Reproduce

From research/NEURA_4 with Python 3.12.16 and NumPy 2.3.5, keep the sibling NEURA_Y/roles.py. The replay uses archived features and weights. Full training may diverge across BLAS kernels.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python natural.py --replay
python check_natural.py
python natural.py --prepare /path/to/numbered/files
```

For a fresh run on different hardware use a clean copy without natural.json or natural_data. [Seed results](natural.json) · [Experiment](natural.py)
