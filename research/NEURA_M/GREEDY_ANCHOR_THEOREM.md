# M1 finite active-grounding result: sharp 49-state pool guarantee

**Status:** proved by the argument below and independently enumerated in `greedy_certificate.py`. Not formally verified by a proof assistant; novelty and priority unchecked. This is a restricted finite group-action result, not a theorem about arbitrary languages.

## Statement

Let X = {0,1,2,3}^3 and G = (S4)^3 ⋊ S3, acting by coordinate permutation and independent symbol bijections. The unknown true translation is g in G. The observer has a pool P ⊆ X of distinct source messages; it can choose x ∈ P and obtain the exact paired target g(x). The prior on G is uniform and noiseless. At each step choose an unused x maximizing conditional entropy of g(x) given the previous paired observations. Then:

1. For every P with |P| ≥ 49, every tie-breaking rule identifies g uniquely after at most four paired observations.
2. There exists a pool of size 48 and lexicographic tie-breaking for which four greedy observations leave two consistent transformations. Thus 49 is sharp for this universal guarantee; it is not a lower bound for all possible non-greedy policies.

## Reduction to stabilizers

By Campaign L's proven stabilizer formula, for any ordered anchor list A, |Stab(A)| = ∏ (4-r_j)! × ∏ m_c!, where r_j is the number of distinct values in column j, and m_c is the multiplicity of each column equality partition. The consistent translations are a coset of Stab(A). Under the uniform posterior, the image of x is uniform on its orbit, so entropy equals log2(|Stab(A)|/|Stab(A∪{x})|) by orbit-stabilizer. Maximizing entropy is exactly minimizing the new stabilizer size. This argument uses no unknown target value to choose x. The initial prior and hypothesis family are crucial.

After the first anchor the stabilizer is 6×6^3 = 1296. Normalize it to a=(0,0,0) by an element of G; this preserves all relevant cardinalities. A second anchor at Hamming distance one gives stabilizer 144, while distances two or three give 48. There are 54 states at distances two or three and only nine at distance one. With at most 15 states missing, an optimal second anchor always exists. Up to the action of the stabilizer of a, there are two representative optimal ordered pairs: b=(0,1,1) and b=(1,1,1).

## Third and fourth anchors: exact counts

For b=(0,1,1), coordinate 1 initially repeats 0, and coordinates 2 and 3 have 0 and 1. A third anchor c with c1=0 cannot minimize the stabilizer (factor 6). If c1 is nonzero and both other coordinates are new (2 or 3), the distinct counts are (2,3,3), and the last two columns have the same discrete equality partition. The stabilizer is 2×2=4. There are 3×2×2=12 choices. To make the fourth anchor identify uniquely, coordinate 1 must take one of its two unused values. The last two columns must obtain different equality patterns on four rows: each has four choices (reuse one of the three old values or use the new one), and 4×3 ordered choices distinguish the patterns. Hence 2×4×3=24 identifying fourth anchors per such c.

If c1 is nonzero and exactly one of c2,c3 is new, the distinct counts are a permutation of (2,3,2), all three equality partitions are different, and the stabilizer is 2×1×2=4. There are 3×2×2×2=24 choices. The two columns with two observed values must each take one of two unused values, and the remaining column can take any of four values. Already distinct partitions remain distinct on adding rows. Hence 2×2×4=16 identifying fourth anchors. If both other coordinates are old, the factorial product is at least 8. Therefore the minimum stabilizer is 4, attained by 36 possible third anchors; their fourth-extension counts are 16 for 24 choices and 24 for 12 choices.

For b=(1,1,1), every column initially has 0 and 1. If all three third-anchor values are new, all three partitions are identical and the stabilizer is 6. If exactly two are new, the distinct counts are a permutation of (3,3,2), giving stabilizer 4 because the two discrete partitions coincide. There are 3×2^3=24 choices, each with 24 identifying fourth anchors by the same 2×4×3 argument. If exactly one value is new, the other two must reuse different old values (0 and 1) to keep all equality partitions distinct; the stabilizer is then 4. There are 3×2×2=12 choices, each with 16 identifying fourth anchors. If the two old values coincide their partitions coincide and the stabilizer is 8; if all values are old the factorial product is at least 8. Thus again 36 third anchors minimize the stabilizer, with 16 fourth extensions for 12 choices and 24 for 24 choices.

In either normalized case, at most 15 excluded states cannot remove all 36 globally optimal third anchors, and cannot remove all of the at least 16 identifying fourth anchors. Therefore entropy-greedy selection has a minimum available stabilizer of 1 after the fourth query, independently of tie-breaking. Since any three anchors have stabilizer >1 by Campaign L, four is also necessary.

## Sharpness: explicit adversarial 48-state pool

Exclude precisely the 16 points with first coordinate in {2,3} and second coordinate in {2,3}, with arbitrary third coordinate. In the remaining pool, lexicographic entropy-greedy selection chooses (0,0,0), (0,1,1), (1,0,2), (0,2,0). The respective stabilizer sizes are 1296,48,4,2. The first three anchors have exactly the excluded 16 points as their identifying fourth extensions. The fourth selected point leaves two elements consistent: identity and swapping symbols 2 and 3 in coordinate 1. Both fix every selected anchor. The guarantee fails at 48 even though all sampled 48-state pools in the confirmation succeeded. The executable certificate checks the concrete greedy choices and both group elements, not merely a low observed accuracy.

## Verification and limitations

Run `python3 research/NEURA_M/greedy_certificate.py OUTPUT_DIRECTORY` with an existing empty output directory. The script enumerates all 82,944 transformations, normalizes the two second-anchor classes, compares 4,579 stabilizer counts against direct enumeration, and verifies the explicit counterexample. CI run 48170308992, job 147846187701, passed at commit eeb39e34269c24069cb0d086a14a775ea4656d5d. The certificate is embedded in m1_confirm_evidence.json. The proof does not imply identification under stochastic/ambiguous targets, incorrect hypothesis families, unpaired observations, or arbitrary machine languages. The finite threshold is a new finding within this project; scientific priority requires separate prior-art assessment.
