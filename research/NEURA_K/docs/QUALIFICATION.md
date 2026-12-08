# Adversarial review and assurance ledger

| Gate / claim | Disposition | Evidence and boundaries |
|---|---|---|
| Parent continuity | PASS | Both archived manifests and ZIP CRCs checked, parent hash validated; original v1.1 bytes preserved. |
| Separate learned state and reward-only discrete training | PASS within code/data-flow scope | Alpha/Beta have disjoint parameter tensors. Sampled integer messages break gradient flow in RL arms; receiver inference consumes only permitted messages/context. Supervised and STE arms separately labeled. |
| Local gradient / Adam agreement | PASS | 43,200 array comparisons and 288 finite differences; three 900-step tapes at identical pre-step state. |
| Free-running trajectory identity | FAIL | 3/3 runs diverged in actions despite identical tapes; max parameter errors recorded. Earlier failed checks preserved. |
| Three-node graph reconstruction under RL | FAIL for exact heldout reconstruction | 16 runs; zero exact heldout reconstruction before/after adaptation. |
| Gradient-assisted graph task feasibility | EMPIRICALLY_VALIDATED in bounded environment | 8 runs; 99.78% familiar and 60.42% known-attribute three-cycle accuracy after adaptation; constant/random/permuted message controls near chance. No productive grammar claim. |
| New concept acquisition | PARTIAL | STE adaptation improves new-attribute exact accuracy from zero to 29.52% on excluded combinations; reward-only fails. Does not demonstrate concept creation outside a fixed observation/output schema. |
| Bidirectional useful questions | PARTIAL / no strong success | 36 runs; mean Q=4 50.69% vs Q=1 48.78%; below one-way heldout oracle 58.33%. No perfect learned dialogue. |
| Transmission of successful compositional source codes | EMPIRICALLY_VALIDATED under chosen intervention | Paired shuffled controls, 7 source clusters; 56 supervised chains, 14 exact-reward chains; source identity and all heldout sets independently replayed. Conditional selection and comparator limitations apply. |
| Cross-lineage universality | REFUTED for tested lineages | Same-source supervised cross-play at G4 83.99%; different-source 3.44%; reward-only G3 different-source 3.27%. |
| Six-bit latent/categorical comparison | EMPIRICALLY_VALIDATED for these architectures | 48 runs; exact BSC enumeration. STE estimator and differing decoder representation constrain inference; not a theorem about optimal latent robustness. |
| Full language/grammar emergence | UNVERIFIED | Finite codes and task reconstruction do not establish productivity, syntax, semantics in general, or consciousness. |
| External independent verification | BLOCKED / UNVERIFIED | One local runtime, shared host and common dependencies. No externally attested disjoint dependency roots or laboratory. |
| Aether Synthesis identity-safe closure | PARTIAL | Used separation of capabilities and dependency-root discipline. No claim of a completed official synthesis audit stack or independently certified SYNTHESIS_WIN. The local NumPy/PyTorch methods are distinct implementations but not distinct attested providers. |
| OS adversarial side channels, broad alphabet/length factorial, cross-platform execution, external benchmark reproduction | UNVERIFIED | Explicit future work; do not promote. |
| Novelty | PRIOR_ART_FOUND | Targeted literature review; no global priority claim. |

## Capability provenance
- Training: local Python CPU / PyTorch, plus manual NumPy policy gradient.
- Verification: separate NumPy replay scripts, finite-difference numerical oracle, exact finite enumeration, cryptographic hash checking. Same local host and dependency roots.
- Literature: public primary papers and survey search. No independent execution capability or external reviewer was acquired.
- Algorithm Foundry, Aether Synthesis, Adversarial Reviewer, Assurance Kernel and Cognitive Expansion Operator instructions consulted as research/assurance procedures, not independent computational actors. Trillion Protocol used as a research workflow directive; no assertion of altered model capabilities.

## Most important falsifiers and residual risks
1. Shuffling breaks many properties simultaneously; matching entropy and exact message inventory does not isolate a single scalar measure of compositionality. Randomization is conditional on selected perfect source codes and paired seed; bootstrap is descriptive over seven clusters.
2. A heldout state split is not an unseen task; structured input/output schemas provide inductive bias. The atom 2 was already a possible input coordinate/output category, initially unsampled. It is not creation of a new ontology.
3. Constant/noise/permutation evaluation of trained receivers demonstrates channel dependence, not all possible no-communication training baselines. Graph fixed-code capacity is an analytical comparator; original J contains trained fixed/random controls.
4. Free-running numerical divergence shows sensitivity to tiny errors and sampled policy trajectories. Rebased gradient equivalence cannot establish same trajectory or replication rate.
5. The noisy latent STE passes the clean derivative through corruptions; estimator bias may account for poor noisy training. Need matched noise-aware estimator, balanced parameter counts and different noise types.
6. Bidirectional query channel failed to outperform an oracle ignoring queries; test dialogue with multi-turn tasks and independent learner designs before any grammar claim.
7. Shared in-process training and same-host replay do not attest adversarial process isolation. No external laboratory replication; historical J process-separated experiment is preserved but not rerun here.
