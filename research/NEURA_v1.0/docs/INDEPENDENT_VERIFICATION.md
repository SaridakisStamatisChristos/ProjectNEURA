# Independent verification and assurance

The primary implementation trains PyTorch MLPs. `verify.py` does not import it: it reconstructs the Cartesian grid and split, checks all training samples exclude held-out states, validates the logged channel alphabet/shape and rewards, independently recomputes exact accuracy and Shannon information using Python Counter, replays saved sender and receiver via NumPy linear algebra, checks parameter separation, verifies fixed baseline/capacity upper bounds, and replays interventions and Gamma. `verify_extended.py` independently checks train-only lexicon mappings, held-out factorizations, reward-only Gamma logs, nested subset selection, new task labels and metrics, and cross-play. Both were executed; read their JSON and log files for the exact check counts and failures. Assertions at training time require each message forward tensor to equal canonical message reconstruction.

Independence is **implementation-level**, not institution-level: the same CPU host, archive, model serialization, experiment designer and experiment state are shared dependencies. The Python and NumPy paths are distinct computations, not distinct attested external providers. Aether Synthesis identity-safe rule therefore prevents claiming external independent replication or an official evidence-closed SYNTHESIS_WIN. The official multi-provider broker audit stack was not executed: no separate attested dependency root was established. Applied Algorithm Foundry evidence gates, Aether Synthesis independence rules, Adversarial Reviewer counterexample approach, Assurance Kernel claim boundaries, and Cognitive Expansion Operator analysis; the named capabilities are methods, not separate hidden autonomous agents.

## Assurance disposition

PASS (bounded): actual training and logged evaluation; canonical channel integrity during execution; disjoint seen/held-out states; capacity checks; independent NumPy sender/receiver inference replay; observer maps from seen states; recorded control outcomes; no parameter sharing between Alpha/Beta; checkpoint and manifest integrity.

PARTIAL: agent isolation is a same-process logical boundary, not OS enforced; independent verifier shares host/serialization and author; random, permutation and ablation controls use frozen receivers, not separately trained no-channel agents; new-task parity is confounded by modular split; transfer tested in same architecture; matched rate but not necessarily matched effective optimization between categorical and quantized models; formal mathematical evidence limited to finite enumeration and elementary bound.

UNVERIFIED: external independent laboratory replication, alternative architectures, strict OS-level information isolation, variable length/recursive grammar, real grounded object relations, open-ended compositional extension, general superiority, cross-platform reproducibility, prospective statistical inference. No full language or consciousness claim.

## Key attack outcomes

- A code that memorizes state IDs can perform well on training; opaque control and held-out combinations expose this.
- A constant/noisy/random message control attacks accidental leakage. Constant channel receiver emits one fixed output; chance on uniform 64-state grid is 1/64. A same-process implementation is not malicious-process isolation.
- High entropy or MI can arise from arbitrary hashes, and high topographic similarity is not a proof of compositionality. The exact train-only positional factorization test is stronger.
- Fixed encoding is a stronger benchmark than chance; it attains 100% with six bits, demonstrating NEURA is not superior to a human-designed code.
- Codebook order and symbol assignments differ between seeds; cross-play is evidence against an innate universal language.
- Structured split is a confound; new random splits sharply reduce success. All failed runs preserved.
