# Four-choice English continuation pilot

Use the [eight source texts and trimming rule](NATURAL.md) from the source identification pilot. Split each book at 75% before making disjoint 64-token passages. Split each passage into 32 opening tokens and the actual next 32. No book identity or passage index is supplied to either agent.

Train ten fresh pairs (40501–40510) for 32,000 decisions each. The sender sees only the opening and emits four eight-way symbols. The listener uses them to rank four endings from the same book, sampled without replacement. Both get a binary reward. Use normalized word counts with training-only inverse document frequency and the top 1,024 training words. Word order inside each half is lost.

Primary outcome is mean accuracy on held-out, randomly grouped quartets. Each ending is correct once for the four openings sharing the same choices. Average over 16 fixed groupings and weight books equally. Compare with the exact average over all message shuffles within each quartet (25% by balance) and direct cosine matching with unrestricted access to the opening. Also measure training accuracy and report per-book results. Repeated groupings and seeds reuse passages. This tests local continuity cues, with no claim about syntax or story comprehension.
