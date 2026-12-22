# V4 observation test

Before training, fix seeds 40301–40330, the pilot split, partial reward, 100,000 joint decisions per condition and no adaptation. Compare the original property banks with two synthetic views of the same four values.

* Pixels show four overlapping lines (row, column and two wrapped diagonals) on one 8×8 grayscale image.
* Text joins four invented three-letter words in scrambled order without spaces. Use counts of adjacent character pairs over eight letters, including across boundaries. Generate a fixed vocabulary and order per object independently of the split. Check for collisions before training.
* Both views use 64 inputs scaled to norm two, matching the original input norm. Neither receives a property ID as a separate feature. Keep the listener, channel and reward fixed.

Primary outcome is exact reconstruction on all 1,024 held-out combinations versus shuffling packets within that set. Report paired seed bootstrap intervals, individual property accuracy and familiar accuracy. Also check text with another word order. This is a test of input representations. The synthetic words already carry meanings and both renderers encode structure. Only the communication protocol is learned.
