# Finite anchor-identifiability theorem

Scope: perfect positional codes on X={0,1,2,3}^3. A perfect positional code is a coordinate permutation followed by three independent symbol bijections. All codes in this family are bijective, and the translations between any two form the group G=(S4)^3 semidirect S3, of order 24^3*6=82,944. This is not a statement about arbitrary languages, or about learning a code from unpaired experience.

## Exact stabilizer formula

Let A be an ordered list of distinct anchor states, expressed in the first code's coordinates. Let r_j be the number of distinct observed values in coordinate j and let P_j be its equality partition of anchor row indices: two rows share a block iff their coordinate-j values agree. Partition the three coordinates into classes of equal P_j, with class multiplicities m_c.

The number of transformations agreeing with any correct translation on all anchors is

    |Stab(A)| = product_j (4-r_j)! * product_c m_c! .

Proof: compose a candidate translation with the inverse of the true translation. It must now fix each anchor in the source coordinate system. A slot permutation can map source column k to target column j iff their equality partitions coincide: a bijection preserves equality and inequality. Conversely, equal partitions give a well-defined bijection between the observed symbols in the two columns, and there are exactly (4-r_j)! bijective completions on the unused symbols. The number of eligible slot permutations is the product of factorials of class sizes. The number of independent bijective completions is invariant under these eligible permutations, yielding the formula. Thus unique identification holds iff every column observes at least three distinct symbols and all three equality partitions are different. This criterion is invariant under all translations in G, since relabeling preserves equality partitions and permuting slots merely reorders columns.

## Minimum anchors

With at most two anchors, some unused-symbol permutation is nontrivial. With exactly three anchors, uniqueness would require each column to observe three distinct values; then all columns have the same discrete equality partition, so any slot permutation with corresponding symbol completions fixes the anchors. Thus no three-anchor set uniquely identifies the translation. Four suffice: rows (0,0,0), (0,1,1), (1,0,2), (2,2,2) give three distinct values in each column and distinct equality partitions (duplicate rows 1/2, 1/3, and 3/4 respectively, one-based). The formula gives 1. This proves the claimed minimum, not that any four anchors suffice.

## Computational check

`l_identifiability.py` exhaustively enumerates every distinct subset of sizes 1,2,3,4 from 64 states. It finds 120,960 unique-identifying four-subsets among 635,376 (19.0375463%). It separately samples 20,000 subsets per larger size with seed 2501; these are estimates, not exhaustive counts. It checks the stabilizer formula against direct enumeration of all 82,944 group elements on 31 sets (including the constructive witness); no disagreements. A numerical equality count is not a formal proof-assistant certificate. The mathematical proof above is independent of the empirical alignment accuracy. The result is a simple finite group-action observation; priority or novelty has not been established, and general group-action stabilizer methods are well known.
