# Natural English pilot

Can a listener identify the source novel of a previously unseen 64-word passage using only four learned symbols? This changes the task from four-property reconstruction to one eight-way choice. Scores cannot be compared directly to earlier v4 percentages.

Before training we set ten seeds 40401–40410 and 32,000 joint decisions each. Use 240 disjoint passages from the early 75% and 80 from the final 25% of each book after trimming front and back matter. Sample uniformly across books. Each split uses evenly spaced nonoverlapping blocks. Use counts of the 512 most frequent training words, lowercase, with no pretrained model. The sender sees counts, the listener sees the packet, and both learn from a single correct/incorrect reward. The target is a fixed book index.

Report mean held-out accuracy against shuffled packets and 12.5% chance. As a sensitivity check, remove capitalized tokens at evaluation to reduce name cues. Compare a direct multinomial naive Bayes classifier trained on the same features. This single split tests source recognition within known books. Word counts discard syntax.
