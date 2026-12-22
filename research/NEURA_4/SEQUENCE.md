# Does word order help continuation selection?

Keep the [continuation pilot](CONTINUATION.md) split, word vocabulary, four symbols, same-book alternatives, 16 test groupings and 32,000 decisions per pair. Repeat seeds 40501–40510 to match the archived word-count runs. Initialize two fresh pairs per seed identically. Train and test one on original text and the other on independent fixed permutations within each 32-token half, preserving counts. Use a different permutation draw for each seed.

Both agents learn 32 independent recurrent traces. A trace retains a learned fraction of its previous state and adds the current word's learned contribution. Scan openings forward and candidate endings backward so both finish at the boundary. Reset between halves. The listener sums the traces selected by the four symbols. Equal retention of one recovers the word-count model.

Primary comparison is original minus scrambled accuracy on unseen passages with books weighted equally. Report a paired 95% bootstrap interval over ten seeds, wins and comparison to the archived word-count model. Also scramble only at test time for the original-trained agents. This tests position and proximity to the boundary. Even a gain would not establish grammar.
