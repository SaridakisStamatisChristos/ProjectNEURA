# Project NEURA
## Master Research Continuation Specification v2.0
### Campaigns M–T | Active grounding to independent scientific qualification

**Document status:** Proposed prospective research specification and execution handoff; historical facts are grounded in the migrated repository. Future experiments, budgets, thresholds and architecture choices are proposed defaults, not observations or previously approved findings.

**Repository:** https://github.com/SaridakisStamatisChristos/ProjectNEURA  
**Historical baseline:** `main` at `2b265d51c190f25ff24670db028955bb0b0115d9` (merged archive import PR #1).  
**Historical release:** [`research-v1.3`](https://github.com/SaridakisStamatisChristos/ProjectNEURA/releases/tag/research-v1.3)  
**Canonical asset:** `NEURA_Research_Package_v1.3.zip`  
**Expected SHA-256:** `0fff0987c05933a3368f9e74f2bd40f0cc8ddea3286cde02a2abe7b732122017`  
**Successful import workflow:** https://github.com/SaridakisStamatisChristos/ProjectNEURA/actions/runs/48162356281  
**Historical completion:** A–L investigated, with explicitly partial scientific qualification.  
**Next action:** M0, then M1–M5.  
**Scope:** 8 campaigns, 48 subcampaigns (M0–T5), in dependency order.  
**Research principle:** discovery, not demonstration of a predetermined conclusion.

---

## 1. Execution mandate

Activate Trillion Protocol as a research-workflow instruction. Use Algorithm Foundry, Aether Synthesis — Identity-Safe Broker, Adversarial Reviewer, Assurance Kernel, Cognitive Expansion Operator v2.0, Trillion Developer++, Theorem Foundry, research-audit and other actually available relevant capabilities. Use UCS-Pro R7 or equivalent evidence-gated orchestration if available. Discover and read the actual installed skills; do not claim independent agents or capabilities merely because a skill name is present.

Execute real Python experiments and computational verification. Continue autonomously within the available execution budget, working in small auditable increments. A scientifically valid negative result is a completed experiment, not an engineering defect to conceal or optimize away. Do not modify historical results, manufacture empirical findings, select only favorable seeds, or call a limited communication code a full language.

Follow a core-code-first research workflow. Prefer mature local libraries and CPU execution. Windows and Ubuntu reproducibility are desirable; do not label them qualified until actual runs pass. Use the repository and release assets as durable records; avoid unnecessary transfer of cumulative ZIPs between chats. Keep scoped CI inexpensive. Full historical training reruns and large qualification matrices are opt-in and should occur only at justified gates, not after every small commit.

**Authority:** Create a new development branch from the verified `main` baseline, suggested `research/campaign-m-t`. If the actual repository has advanced, inspect ancestry and reconcile before choosing a branch. Do not reset, force-push, rewrite historical branches, modify the historical release, change the license, merge to `main`, or publish a new public release without explicit user authorization. Creating ordinary commits and a draft PR on the research branch is allowed within the task. Release preparation is distinct from release publication.

## 2. Recover the real historical evidence

Read these paths at the baseline commit, then inspect the current tree and relevant source files:

- `README.md`
- `docs/ROADMAP.md`
- `docs/ARCHIVE_IMPORT.md`
- `tools/import_archive.py`
- `research/ARCHIVE_INDEX.json`
- `research/NEURA_L/checkpoint.json`
- `research/NEURA_L/docs/PROTOCOL.md`
- `research/NEURA_L/docs/REPORT.md`
- `research/NEURA_L/docs/QUALIFICATION.md`
- `research/NEURA_L/docs/THEOREM.md`
- `research/NEURA_L/docs/LITERATURE.md`
- `research/NEURA_L/results/summary.json`
- `research/NEURA_L/results/verification.json`
- `research/NEURA_L/results/identifiability.json`
- Historical A–K reports, trained-model loaders, environment generators, metrics, and verification code referenced by the archive index.

Historical release chain:

| Package | Campaigns | Manifest entries | Curated files | Python files | SHA-256 |
|---|---|---:|---:|---:|---|
| v1.0 | A–I | 557 | 44 | 10 | `1472f0c54ba24bfd1589ada67beaeeda37ae5fd9ebe380d3780f609adacd08a7` |
| v1.1 | J | 108 | 38 | 9 | `b7a6b93e3919080bf7e23569dfb78155197f6fdf7f81c608250bb8eeea85e86b` |
| v1.2 | K | 114 | 65 | 13 | `90a85ee60eb7819742712f09226ae70f3079f419fa9782fbb0c0b02b9391b897` |
| v1.3 | L | 90 | 53 | 8 | `0fff0987c05933a3368f9e74f2bd40f0cc8ddea3286cde02a2abe7b732122017` |
| Total | A–L | 869 | 200 | 40 | — |

The GitHub release import passed download, archive verification, Python syntax checks and publication of a review branch. PR #1 was merged. The previous chat confirmed representative files and the committed index but did not independently redownload the release. M0 must verify actual release bytes and all curated hashes rather than treating this handoff as a substitute for evidence.

On an authenticated network-enabled machine, use a workflow equivalent to:

```bash
git clone https://github.com/SaridakisStamatisChristos/ProjectNEURA.git
cd ProjectNEURA
git fetch origin
git rev-parse origin/main
git merge-base --is-ancestor 2b265d51c190f25ff24670db028955bb0b0115d9 origin/main
# Inspect branch history and instructions before creating the development branch.
mkdir -p archives
gh release download research-v1.3 --repo SaridakisStamatisChristos/ProjectNEURA \
  --pattern NEURA_Research_Package_v1.3.zip --dir archives
python tools/import_archive.py archives/NEURA_Research_Package_v1.3.zip --full
# The importer refuses differing preexisting outputs; investigate any conflict.
```

Run the importer in a clean checkout or scratch destination. Extracted `workspaces/` and `archives/` remain ignored; historical workspaces are read-only inputs. Copy files needed for re-execution into a separate run directory. If runtime network access is blocked, use authorized GitHub Actions, Work cloud browser or an explicitly provided authenticated environment. Record any blocked requirement; never regenerate missing historical bytes and present them as originals. Do not use unrelated external services as an unapproved file-transfer route.

## 3. Historical evidence and scientific boundary

The historical results below are reported by previous research artifacts; they are not newly executed here. The detailed reports and raw evidence take precedence over this synopsis.

| Historical finding | Result | Interpretation boundary |
|---|---|---|
| Perfect finite positional codes | 10 observed across v1.0–v1.1 | Selected successful runs in a restricted structured environment, not inevitable language emergence |
| Initial reward-only perfect codes | 3/15 under original split | Alternative splits produced substantially weaker outcomes |
| Campaign J structured vs opaque inputs | Modular held-out accuracy 52.71% vs 1.25% under tested conditions | Factorized observations are a strong inductive bias |
| Campaign J token interventions | 86,016/86,016 expected changes for seven perfect codes | Exhaustive for those codes and interventions, not a universal semantic result |
| Campaign K supervised generation 4 | 84.37% vs 5.36% shuffled-code control | Selected historical lineages; supervised transmission |
| Campaign K reward-only generation 3 | 83.21% vs 2.50% shuffled control | Bounded cultural transmission, not open-ended evolution |
| Campaign K relational reward-only agents | Zero exact held-out graph reconstruction in tested variable-length arms | Strong negative finding; do not discard |
| Campaign L learned Q/A | 76.39% vs 64.58% matched-total-bit trained one-way | Exact model-assisted optimization, not strict reward-only; directional allocation and compute differ |
| Campaign L sampled Q/A | 48.61% vs 46.53% sampled one-way | Descriptive interval for difference includes zero; centralized entropy regularizer |
| Campaign L graph curriculum STE | 69.81% unfamiliar motifs; 61.82% four-node graphs | Balanced binary edge prediction (chance 50%), not exact graph reconstruction |
| Campaign L restricted translation | 98.64% with 8 paired observations; 100% with 16 in perfect-code trials | Assumed positional bijections; perfect targets and selected sources; supervised paired grounding |
| Campaign L mathematical result | Four chosen anchors suffice; three cannot | Elementary result for the restricted finite group, not arbitrary languages |
| Campaign L noisy training | Improvement only in tested STE arm; degradation in other arms | No universal noise-training benefit |
| Campaign L computational scope | 176 training trajectories; 12,134,400 exposures; 4,368 alignment trials; 14,501 local checks + 31 direct math comparisons | Exposures/trials/checks are not independent replications |

### 3.1 Mathematical result to preserve

For positional bijections on four symbols across three positions, the translation group is `(S4)^3 ⋊ S3`, with cardinality `24^3 × 6 = 82,944`.

For an anchor set A, let r_j denote observed distinct values in column j and let the column equality partitions have multiplicities m_c. The stabilizer has size:

`|Stab(A)| = product_j (4 - r_j)! × product_c m_c!`.

Unique translation requires each column to observe at least three values and the three equality partitions to be distinct. Three anchors cannot achieve both conditions; four can. The original exhaustive count is 120,960 unique-identifying four-subsets among 635,376 (19.04%). See `research/NEURA_L/docs/THEOREM.md` for the complete proof and enumeration source. This result is neither a formal proof-assistant certificate nor an established novel theorem in the literature. Use it as a restricted mathematical oracle/control, not a semantic mapping supplied to agents in unstructured-learning arms.

### 3.2 Unresolved questions

- Productive grammar, recursive composition, genuinely novel concept acquisition, open-ended vocabulary growth and unsupervised interoperability remain unproven.
- Graph results do not establish reconstruction, arbitrary-size generalization, or a new ontology.
- No optimal four-bit one-way oracle was established for the Campaign L dialogue comparator.
- Existing cross-language experiments selected known successful source protocols and assumed a translation family; no general translation mechanism was shown.
- Independent implementations on the same host have value but share common-cause risks. External scientific replication, cross-platform qualification, the full identity-safe Aether Synthesis audit and published benchmark reproduction remain open.
- Existing results have precedents in emergent communication and iterated learning. Novelty, priority and publication acceptance must not be assumed.
- No consciousness, sentience, autonomous general intelligence, or access to proprietary language-model hidden states was established or is claimed.

## 4. Scientific and computational contracts

### 4.1 Agent and environment isolation

Implement Alpha (private observation), Beta (receiver/private task query where applicable), Gamma (fresh learner), Observer (logs and analysis), and Independent Verifier (separate evaluation implementation). In population experiments instantiate distinct agents with separate weights, random generators and explicit access rights. Environment owns labels, task generation, reward and splits. For strict reward-only experiments, agent updates receive their own observations, their actions, received wire messages and the declared scalar reward; do not pass peer weights, gradients, hidden states, training labels, per-attribute losses, joint distributions, or a centralized entropy term. No direct state inspection by peers.

Separate process experiments use spawned workers, fixed message schemas, copied buffers, separately seeded RNGs, controlled environment orchestration, bounded queues/timeouts and no incidental shared-state channel. A process boundary is not a security sandbox. Explicitly document residual side channels; no unrestricted network, shell, file access or tool actions for experimental agents. Keep arbitrary tokens and all messages observable to the authorized observer. Do not implement covert channels or attempt to bypass oversight. Treat messages as data, never as executable instructions.

Distinguish these modes in every report: (1) conversational simulation only, (2) executed nonlearning simulation, (3) learned discrete communication, (4) learned continuous or quantized latent communication, (5) model-assisted joint optimization, (6) genuinely isolated reward-only learning, and (7) evidence-supported compositional generalization. These categories are not interchangeable.

### 4.2 Wire protocol and budgets

Each wire event records sender, receiver, direction, turn, episode, timestamp or monotonic sequence, channel type, nominal alphabet, actual symbol sequence or quantized bytes, EOS/length and framing where applicable, bit cost, corruption mask and RNG provenance. Preserve clean and received messages separately. For non-power-of-two alphabets state whether fixed-width `ceil(log2 K)` or a specified entropy coder is used. Record alphabet entropy independently of transmitted bits. Count EOS, headers, query, answer, padding if transmitted, retransmissions and feedback bits available to agents. Timing and silence must not encode data unless explicitly defined and counted. Fixed budgets must be enforced by the environment, not voluntarily by an agent. For continuous messages report dtype, dimensionality, dynamic range, quantization and noise; never equate arbitrary real-valued coordinates to finite bits without a model.

Match one-way and interactive baselines on total and, wherever possible, directional budgets; where direction differs, report the comparator as a different allocation, not strictly identical. Compare learning steps, environment interactions, parameters, wall time and FLOP estimates where practical. Centralized exact-expectation, supervised and engineered codes are labeled oracles/controls, not reward-only findings.

### 4.3 Data and experimental design

Generate datasets from explicit versioned environment rules. Distinguish train, development and locked test sets. Freeze split IDs, seeds, environment configs, primary hypotheses and thresholds before opening test results. Include modular, random and structurally adversarial holdouts as relevant; never rely on a single favorable split. Check disjointness by canonical state identity, and where applicable by isomorphism class, expression equivalence or hidden concept. Preserve duplicate-generation statistics and rejection rules. Treat the independent seed or lineage as the primary sampling unit rather than individual correlated messages.

**Proposed default seed policy:** 5 pilot seeds, 20 confirmatory paired seeds per main arm when affordable, disjoint reserved replication seeds; use seed ranges recorded in a prospective configuration before execution. Small exhaustive finite mathematical tests do not require training seeds. Do not drop failed seeds. Any adaptive budget extension must be prospectively specified or labeled exploratory. Use comparable optimization budgets, select hyperparameters on validation only, and retain failed runs. If 20-seed confirmation is infeasible, report actual sample count and mark confirmation partial. Independent external qualification cannot be replaced by more local seeds.

**Proposed decision criteria:** for binary tasks, compare with balanced 50% chance and matched controls; for multiclass or structured tasks compute task-specific chance, Bayes/no-channel bound and oracle where tractable. A meaningful comparative result defaults to a paired seed-level improvement of at least five percentage points and a two-sided 95% confidence interval excluding zero, unless the preregistered task uses a justified alternative (e.g. anchor-count reduction, distortion, or sample complexity). Report paired bootstrap or appropriate exact/permutation tests; document multiplicity correction for confirmatory families, effects and intervals. These thresholds guide evidence classification, not the decision to retain outcomes. No post-hoc metric or threshold switching.

### 4.4 Required measurement and provenance

Record task exact accuracy, per-attribute accuracy and relevant structured loss; confusion and calibration when justified; communication rate, effective entropy and mutual information; topographic similarity with specified distances and permutation significance; semantic consistency and intervention results; composition generalization; transfer sample efficiency; robustness to noise; cross-play; population lineage; learning curves and seed variation. For empirical entropy and MI identify finite-sample bias, estimator and uncertainty. For deterministic encoders with uniformly sampled finite states, H(M)=I(X;M) only under the stated assumptions; noisy/stochastic channels require conditional entropy or another justified estimator. Treat topographic similarity as correlational, not proof of grammar. Use task-appropriate exact or normalized graph/tree/edit metrics and canonical identities. Archive all raw messages or sufficient losslessly encoded records, not just aggregate results. If a necessary recording mode is unaffordable, mark that evidence incomplete.

Every run records source commit, dependency versions, platform, CPU/GPU, random seeds, actual split, model and optimizer configuration, actual budget, duration, exit state, artifacts, and SHA-256 manifest. Capture errors, timeouts and numerical divergence. Do not report a run as successful until its outputs and exit status have been checked. Checkpoint between subcampaigns and after significant run batches; never reconstruct state from an optimistic narrative alone.

### 4.5 Evidence status and claim separation

Use two independent axes:

- **Execution gate:** `PENDING`, `RUNNING`, `VERIFIED`, `PARTIAL`, `BLOCKED`, `FAILED_INTEGRITY`. A gate is VERIFIED when its preregistered experiment actually executed, outputs are preserved, and required verification passed. It need not support its hypothesis.
- **Scientific outcome:** `SUPPORTED_BOUNDED`, `NOT_SUPPORTED`, `INCONCLUSIVE`, `NOT_TESTED`, `REFUTED_WITH_WITNESS`.

Keep novelty independent: `UNCHECKED`, `PRIOR_ART_FOUND`, `POSSIBLY_NOVEL`, `NOVELTY_SUPPORTED` (qualified, never guaranteed). Proof status is `CONJECTURE`, `PROVED` only with a complete checkable argument, or `FORMALLY_VERIFIED` only with an actual successful checker run and no unresolved proof obligations. A green CI run cannot establish a scientific hypothesis. Verification check counts cannot be described as independent replications.

## 5. Campaign M — Active grounding, adaptive interoperability and independent benchmark qualification

**Purpose:** Determine whether unfamiliar communication systems can establish usable alignment through actively chosen shared experiences or strictly limited interaction. This extends, rather than replaces, Campaign L's supervised positional adapter. Follow the historical M0–M5 ordering exactly.

| Gate | Implementation and executed experiment | Required evidence and falsification |
|---|---|---|
| M0 — Recover/freeze | Verify baseline ancestry, original release chain (869 manifest entries), curated files, available runtimes and controls. Write prospective M protocol and initialize evidence ledger and reproducible branch. | Hash/CRC checks, source inventory, immutable baseline, resource plan, seed/split manifests. If full asset cannot be fetched, M0 is PARTIAL/BLOCKED; no claim of restored raw evidence. |
| M1 — Active alignment | Implement random, diversity and information-gain anchor selection over unknown correspondences; evaluate selected perfect, unselected independently trained, nonbijective and nonpositional code pairs. Use Campaign L group oracle only in a clearly labeled restricted arm. Add learning-based adapter and constant/no-pair controls. | Held-out translation and cross-task reward vs 1/2/4/8/16/24 shared observations; count all queries and label feedback; compare same anchor budget and data. Distinguish active paired grounding from reward-only or fully unpaired alignment. Preserve source/target pair clustering and withheld-state accuracy. |
| M2 — Interactive repair | Train separately spawned agents with strict scalar task rewards, adaptive stopping and bounded turn budget. Compare one-way, fixed questions, frozen/random questions, learned questions, model-assisted exact expectation and no-channel controls. Use small exact finite tasks and at least two held-out geometries. | Reward/bit accounting, process-interface tests, randomized query intervention, receiver-only baseline, exact oracle when tractable; demonstrate whether interactive learning improves actual downstream task success, not just message matching. |
| M3 — Grounded graph/set abstraction | Use variable-size graph and set predicate tasks with unseen relation types, sizes and motifs. Compare invariant architectures vs flattened encoders, curriculum vs uniform, sparse vs dense auxiliary rewards. Prevent graph-isomorphism leakage. | Canonical split audit, chance-balanced and exact structured metrics reported separately, transfer to genuine unseen sizes without silently changing output schema, permutation tests, ablations. Document inductive biases explicitly. |
| M4 — Rate–distortion and redundancy | Compare categorical and quantized latent channels across 2/4/6/8/12-bit budgets; clean/BSC/erasure conditions, adaptive redundancy and fixed engineered codes. Match budgets and report compute. | Exact finite channel enumeration where feasible, empirical channel corruption audit, rate–distortion curves, clean-vs-noisy held-out accuracy, entropy and error statistics. Negative results retained; no general robustness claim. |
| M5 — Published benchmark and local qualification | Obtain a pinned upstream emergent-communication benchmark on an authorized network runtime (e.g. EGG or code associated with Li/Bowling or Ren et al.); inspect license, dependency pins, task definitions. Reproduce at least one reported configuration if feasible. Execute local independent replay and attempt external independence qualification. | Upstream URL/commit, license, environment, commands, actual results and deviations; no reproduction claim if acquisition or exact comparison fails. Archive M evidence and continuation state. |

**Primary hypotheses:** active selection reduces grounding cost relative to random at comparable held-out task quality; strict reward-only interaction improves matched baseline under at least one task; structured curriculum benefits transfer without hidden task mappings. Test separately. If no hypothesis survives, M can still conclude with qualified negative findings. Do not proceed to strong claims about language negotiation without distinguishing anchor labels, scalar reward and unpaired observation.

## 6. Campaign N — Productive grammar and recursive composition

**Purpose:** Go beyond finite positional codes; test whether learned sequences can encode compositional expressions at unseen complexity. Grammar of the *environment* may be defined by the experimenter; grammar of the *message* must not be prescribed in the emergence arms.

| Gate | Implementation and executed experiment | Required evidence and falsification |
|---|---|---|
| N0 — Task semantics and holdouts | Define typed expression trees, reusable operators, relations, ordered roles and evaluator. Construct systematic train/test splits by composition, tree shape, operator pairing and depth, with semantic equivalence checks. | Reference evaluator tests, disjoint canonical identities, train depth 1–3 and prospective depth 4–5 test (or declared bounded alternative). Prevent expression-ID leakage. |
| N1 — Unconstrained variable-length signaling | Train autoregressive discrete sender/receiver agents with arbitrary alphabet, EOS and bounded messages; compare reward-only, model-assisted and fixed-length controls. | Raw sequences, bit budgets, termination checks, exact reconstruction and evaluation of denotation; no manually assigned operators/tokens. |
| N2 — Systematic composition | Hold out combinations of familiar primitives and operators. Compare unstructured recurrent/attention models, explicit structural inductive bias and holistic memorization baseline. | Exact and semantic-equivalence accuracy, disjoint holdouts, repeated seeds, message substitution and position ablation, architecture bias disclosure. |
| N3 — Recursive productivity | Evaluate deeper trees, repeated operators, scope reversal, argument swapping, and unfamiliar structures. Train only on shallow depths; no evaluation-time fitting. | Accuracy by depth and size; matched capacity and context; explicit failures, invalid parse rates, counterexamples. A success at finite depth is bounded extrapolation, not unbounded recursion. |
| N4 — Observer grammar induction | Fit independent n-gram, probabilistic finite-state, grammar-induction or description-length observer models on training messages only. Infer provisional rules and test on withheld messages and interventions. | Held-out likelihood/compression, semantic prediction, rule stability across seeds, model-selection cost; rule extraction must outperform matched memorization and shuffled baselines. Do not retrofit a grammar to test data. |
| N5 — Qualification | Independently replay semantics, test confounded splits, equal denotation but different structures, adversarial substitutions and fixed engineered grammar. | Separate evidence ledger for positional semantics, productivity, recursion and observer interpretation. No complete-language claim. Preserve all counterexamples and open gaps. |

**Positive-evidence standard:** held-out compositional or deeper-expression success above relevant matched memorization, random and no-channel controls, with interpretable causal reuse on withheld states. A decoder memorizing the complete finite test universe or a known external grammar does not qualify as message grammar emergence.

## 7. Campaign O — Autonomous concept formation

**Purpose:** Investigate whether agents learn task-relevant abstractions not supplied as named categories or supervised semantic features. New values in known one-hot slots are not sufficient evidence of concept formation.

| Gate | Implementation and executed experiment | Required evidence and falsification |
|---|---|---|
| O0 — Grounded world | Define procedural worlds with continuous observations, hidden causal factors, compositional objects, affordances and intervention API. Use simulator truth only for environment reward and observer evaluation. | Split by underlying latent factors and generative regimes; no concept labels as agent input in discovery arms; audit rendering artifacts and nuisance correlation. |
| O1 — Nonlinguistic representation | Learn state abstractions through prediction, contrastive objectives or reward-only policies, with capacity-matched opaque, raw and supervised-feature controls. | Held-out prediction, intervention transfer, representation probes trained separately, complexity and capacity. Supervised features are oracle controls. |
| O2 — Grounded symbolic communication | Pair independently initialized agents; constrain messages and train on reconstruction, reference games and affordance tasks. Change surface appearance while preserving latent relation. | Task reward, cross-view transfer, message invariance and causal concept interventions; compare raw vs structured inputs and randomized nuisance features. |
| O3 — Novel concept exposure | Introduce new factor, relation or affordance after baseline training. Compare frozen, limited-adaptation, continual learning and oracle concept labels. | Adaptation sample efficiency, old-concept retention, transfer to unused combinations, no test leakage. Distinguish new value, new relation, and newly learned predictive partition. |
| O4 — Reusable abstraction | Test whether the same learned distinction supports different tasks and contexts without full retraining; independently identify candidate latent clusters and their causal function. | Cross-task transfer, held-out concept probe, intervention fidelity, competing nuisance explanations, task-alignment controls. Report concepts as operational predictive abstractions. |
| O5 — Qualification | Stress under spurious correlations, observational aliases, distribution shift and non-identifiability; test alternative seeds and independent environment evaluator. | Evidence for/against grounded abstraction, counterexamples, explicit limits of identifiability. No claim of human-like conceptual understanding or ontology discovery beyond observed behavior. |

## 8. Campaign P — Open-ended vocabulary evolution

**Purpose:** Test limited adaptive lexicon expansion under changing environments. Unlimited growth is not assumed or required; all simulations have bounded resources and stopping rules.

| Gate | Implementation and executed experiment | Required evidence and falsification |
|---|---|---|
| P0 — Environment stream | Define reproducible nonstationary concept/task introduction, removal, recurrence and novelty schedules; set fixed max alphabet/length/compute with growth arms. | Prospective stream configs, novelty criteria, hidden factor audit, exact cost model and stop policy. |
| P1 — Lexicon expansion | Permit allocation of previously unused arbitrary symbols or variable-length sequences under explicit cost. Compare fixed vocabulary, adaptive allocation, random allocation and engineered dictionary control. | Actual vocabulary utilization, effective bits, reward and growth cost; allocation mechanics disclosed, no meanings assigned by environment. |
| P2 — Retention and forgetting | Train across sequential shifts; compare rehearsal, no rehearsal and limited memory. Evaluate frozen historical states and new concepts. | Old/new held-out performance, forgetting curves, token collisions, meaning drift and adaptation cost. |
| P3 — Compositional reuse vs new tokens | Present new combinations and genuinely new distinctions; test whether existing morpheme-like units are reused rather than wholly novel memorized codes. | Intervention and held-out transfer; compare holistic lookup, fixed compositional oracle and shuffled code inventory. Track token/sequence reuse and ambiguity. |
| P4 — Negotiation and repair | Add unfamiliar agents and conflicting conventions; test bounded introduction/repair dialogues and consistency after rejoining. | Communication cost, downstream reward, recovery time, drift, no hidden shared mapping. Separate supervised, paired and strict reward-only modes. |
| P5 — Qualification | Evaluate multiple prospective stream seeds, adversarial recurrence, long-tail classes, budget exhaustion and failure recovery. | Rate/utility/retention trade-offs, complete lineage, negative outcomes. Describe only bounded adaptive evolution, not proof of indefinitely open-ended language. |

## 9. Campaign Q — Multi-agent linguistic societies

**Purpose:** Investigate how communication conventions spread, persist and diverge in heterogeneous agent populations under controlled interaction topology.

| Gate | Implementation and executed experiment | Required evidence and falsification |
|---|---|---|
| Q0 — Population simulator | Implement independently initialized agents, per-agent state, bounded interactions, explicit graph topologies, agent turnover, lineage and observer. | Deterministic scheduler tests, isolated state checks, no hidden shared model; population-size and compute limits. |
| Q1 — Topology and coordination | Compare fully connected, ring, clustered and small-world interaction graphs with matched interaction counts and tasks. Train on unselected seeds. | Pairwise cross-play matrix, population reward, convergence time, diversity and connectivity controls. Report unequal opportunity if present. |
| Q2 — Generational learning | Replace agents at fixed turnover rates, compare strict reward-only, imitation, mixed transmission, shuffled code and no-teacher controls. | Lineage-level uncertainty, held-out accuracy by generation, retention, forgetting and transmission cost. Include all lineages, not just prior perfect ones. |
| Q3 — Dialects and reconnection | Isolate subpopulations, allow bounded independent evolution, then reconnect with or without adaptive alignment. | Within/between-group reward, code drift, alignment budget, zero-shot and limited adaptation cross-play, confound controls. |
| Q4 — Diversity and convention stability | Introduce heterogeneous architectures, incentives and task distributions; test minority/newcomer communication without imposing uniform language. | Distribution of performance, not only mean; convention diversity, communicative failure and stability; matched common-task control. |
| Q5 — Qualification | Repeat population conditions with independent topology seeds, label permutation, turnover perturbations and random/shuffled alternatives. | Full population lineage and interaction records; evidence for bounded convention propagation, dialect formation or failure. No universal machine culture claim. |

## 10. Campaign R — Hybrid symbolic–latent communication

**Purpose:** Compare discrete, quantized latent and hybrid messages under physically comparable information budgets, distortion and task objectives; test whether hybrid channels yield complementary useful structure.

| Gate | Implementation and executed experiment | Required evidence and falsification |
|---|---|---|
| R0 — Codec contract | Implement explicit bit pack/unpack, quantizers, code lengths and error models. Disclose fixed headers and saturation; continuous unquantized reference separate. | Exhaustive round-trip tests on bounded alphabet, bit accounting and noise validation; no analog infinite-capacity comparisons. |
| R1 — Matched channels | Train categorical, quantized vector, hybrid and fixed code controls on same tasks and bit budgets (proposed 4/8/12/16). Match parameter/interaction budgets or report differences. | Rate–distortion curves, task metrics, entropy/MI, actual resource logs, held-out splits and seed uncertainty. |
| R2 — Hybrid specialization | Permit learned allocation between discrete and latent components without manual semantic assignment; ablate each component at inference and training. | Joint vs component-only performance, allocated bits, conditional contribution, substitutions, avoid declaring disentanglement from correlation alone. |
| R3 — Robustness and adaptation | Compare noise types, burst errors, erasures and unseen channel conditions; learned redundancy vs matched repetition/parity or classical coding where appropriate. | Test-time corruption audit, exact oracle for small cases, clean performance, robust Pareto frontier and failures. |
| R4 — Grounded and compositional transfer | Evaluate on N/O tasks with unseen structures, cross-task transfer, and fresh Gamma receivers. Compare equal-budget and matched-compute arms. | Generalization, learnability, robustness, interpretability; no hidden-state access outside local neural models. |
| R5 — Qualification | Independent decoder replay, bit-budget audit, calibration and statistical comparison; profile CPU cost and memory. | Exact wire consistency and bounded claim; retain noncompetitive results. Hybrid channels need not win. |

## 11. Campaign S — Cross-architecture interoperability

**Purpose:** Determine whether communication conventions can be acquired by agents with independently developed architectures, objectives and representations, without assuming shared latent spaces or universal semantics.

| Gate | Implementation and executed experiment | Required evidence and falsification |
|---|---|---|
| S0 — Architecture and interface matrix | Define MLP, recurrent, attention, tabular and graph-based agents as applicable. Establish common observable wire and task interfaces, not common internal embeddings. | Independent initializations and parameter ownership; compatibility tests; capability ledger. |
| S1 — Unadapted cross-play | Evaluate source/target populations across architectures, seeds and code families with no retraining. | Full cross-play matrix, lineage separation, chance and shared-training controls; show incompatibility honestly. |
| S2 — Few-shot adaptation | Compare fixed adapters, learned adapters, active grounding and scalar-reward-only negotiation with held-out tasks. | Anchor/interaction efficiency, task success vs message equality, resource and label accounting; nonbijective and ambiguous cases. |
| S3 — Unpaired alignment test | Provide unpaired observations only in the strict arm; compare with paired and reward-based anchors. Include intentionally indistinguishable symmetric code worlds. | Demonstrate identifiability limits; random guessing and observer oracle; no claim of recoverable semantics where observational symmetry prevents it. |
| S4 — Generalization beyond original environment | Transfer across environment renderings, relation schemas and tasks with prospective compatibility assumptions; evaluate open-set rejection and graceful degradation. | Zero/few-shot task results, calibration/rejection metrics, unknown-concept handling, evidence of transfer vs shared labels. |
| S5 — Qualification | Reproduce selected comparisons with independent implementation and new source populations; verify adapters never use test labels or peer hidden states. | Cross-architecture evidence matrix, leakage audit, failure cases, generality bounds. External identity-safe independence only if attested. |

## 12. Campaign T — Independent scientific qualification and publication preparation

**Purpose:** Build the final reproducible research record, with claims calibrated to evidence. Publication submission and public release require separate user authorization.

| Gate | Implementation and executed experiment | Required evidence and falsification |
|---|---|---|
| T0 — Evidence reconciliation | Reconstruct A–S claim–evidence graph, artifact hashes, run lineage, versioned environments, prospective/exploratory classification and negative results. | All claims mapped to exact artifacts, scripts and commit; contradictions resolved or visible; no missing-data invention. |
| T1 — Independent replication | Select strongest positive and negative findings prospectively. Reproduce with separately authored implementations, different seeds and an external runtime/lab where authorized. | Executed commands, versions, deviations, independent dependency roots and uncertainty. Same-host replay is local verification only. |
| T2 — Mathematical qualification | Audit every theorem and conjecture, especially finite anchor identifiability, translation ambiguities, rate bounds and any new results. Attempt formal checking where available. | Complete proofs with assumptions, counterexamples, independent enumeration/checker logs. No new theorem without proof. |
| T3 — Prior art and novelty | Search primary literature and benchmark repositories for each strongest mechanism and theorem; compare directly, including contrary findings. | Dated queries, verified sources/DOIs or arXiv IDs, source-to-claim map, overlap and novelty assessment. No priority claim from timestamp alone. |
| T4 — Reproducibility and integrity | Run scoped CI and final justified matrix on Linux/Windows where feasible, artifact restoration, message audits, leakage controls and independent recomputation. | Environment lock/pins, archived logs, exact manifests, reproducibility deviations, data/code license audit, Aether Synthesis identity-safe audit if prerequisites actually exist. |
| T5 — Research synthesis | Write research manuscript, full methods, evidence tables, limitations, negative results, reproducibility guide and release candidate. Prepare draft PR and release assets. | Every claim independently traceable; primary and exploratory results separated; external replication status explicit; no automatic merge, submission or release publication. |

**Publication standard:** A paper may be scientifically valuable for reproducible conditional findings, failure modes, methodology and a correctly scoped mathematical result even if the original ambition of open-ended language is not achieved. Do not inflate conclusions to achieve publication.

## 13. Implementation architecture and interfaces

Preserve all original `research/NEURA_v1.0`, `research/NEURA_J`, `research/NEURA_K` and `research/NEURA_L` artifacts. Reuse historical code only after checking interfaces; avoid gratuitous rewrites. A suggested additive architecture is:

```text
ProjectNEURA/
  research/                     # Immutable imported historical directories
    NEURA_M/                    # New experiment code, curated reports/results
    NEURA_N/ ... NEURA_T/
  neura/                        # Shared library only where genuinely useful
    environments/               # State generators, reference task evaluators
    agents/                     # Sender/receiver/gamma models, adapters
    channels/                   # Validated discrete/latent wire and budgets
    learning/                   # Reward-only and model-assisted, separated
    population/                 # Scheduler, lineage and cross-play
    analysis/                   # Metrics, interventions, grammar observers
    verification/               # Reference checks and replay
    artifacts/                  # Configs, manifests, checkpoint schemas
  configs/                      # Versioned experiment and split manifests
  tests/                        # Focused unit/property/regression tests
  docs/                         # Prospective protocol, handoffs, ledgers
  tools/                        # Archive import, export, validation, runner
  .github/workflows/             # Scoped checks and opt-in campaign execution
  archives/                     # Ignored local verified release assets
  workspaces/                   # Ignored full extracted originals
  runs/                         # Ignored raw run outputs (add ignore rule)
```

This layout is proposed, not a demand to reorganize existing files. Prefer small dependency-light interfaces such as:

```python
# Conceptual contracts, not implementations.
# Observation, Message, Feedback and Result should be validated immutable data.
class Environment:
    def reset(self, *, seed, split): ...
    def private_observation(self, agent_id): ...
    def evaluate(self, action): ...

class Agent:
    def act(self, private_observation, received_messages, budget): ...
    def update(self, own_transition, scalar_reward): ...  # strict reward-only mode

class Channel:
    def transmit(self, message, *, direction, budget, rng): ...

class Observer:
    def record(self, immutable_event): ...

class Verifier:
    def replay(self, run_manifest, artifact_root): ...
```

Provide a practical CLI (names may adapt to the existing repository) for `plan`, `run`, `resume`, `verify`, `report`, `export` and `inspect`. Each command must have bounded execution, explicit configuration, seed and output path; no accidental full sweep as default. Pilot and confirmatory configurations are distinct. Save model parameters safely (e.g. NPZ or safe tensor formats); avoid deserializing untrusted executable pickles. Prefer JSON/JSONL, CSV or Parquet for typed results, losslessly compressed logs, NumPy/SciPy/PyTorch CPU, mature graph utilities and standard Python multiprocessing. Pin dependencies after actual compatibility checks. Avoid unnecessary proprietary services and external model APIs.

## 14. Durable evidence, CI and release strategy

### 14.1 Run artifact structure

Each run or immutable run batch includes:

- `config.json` (hypothesis, environment, seeds, split, channel, reward, budget, model, source commit, preregistration ID).
- `environment.json` and dependency lock/snapshot.
- `datasets/` or deterministic generators plus exact hashes and split IDs.
- `messages.*` (lossless raw wire data and event schema).
- `models/` (trained parameters and loading instructions where applicable).
- `metrics.json`, `summary.csv`, confidence intervals and figures.
- `verification.json`, reference-check logs and failing witnesses.
- `negative_results.md`, limitations and result classification.
- `SHA256SUMS`, provenance and exact rerun commands.

A campaign produces a protocol, report, evidence ledger, verification report, literature/novelty update, specimens where supported, and continuation checkpoint. Commit source and curated compact results, not binary logs/models or nested ZIPs in Git. Attach large immutable assets to authorized GitHub releases or retain them in appropriate authenticated artifact storage pending release. GitHub Actions artifacts can expire: record retention, preserve canonical release candidates separately, never claim durable preservation until verified. No public asset should contain credentials, private observations from real people, or unrelated user material; simulated environmental states are the research data.

### 14.2 Ledger minimum fields

```json
{
  "gate_id": "M1",
  "baseline_commit": "2b265d51c190f25ff24670db028955bb0b0115d9",
  "predecessor_gate": "M0",
  "execution_status": "PENDING",
  "scientific_outcome": "NOT_TESTED",
  "hypotheses": [],
  "preregistration_ref": null,
  "source_commit": null,
  "run_ids": [],
  "evidence": [],
  "verification": [],
  "failures": [],
  "limitations": [],
  "next_action": "Specify and run prospective active-alignment pilot"
}
```

Use a JSON Schema or Pydantic validation model if useful. Gate transitions must require observed evidence; reject dangling file references, missing digests, stale run provenance, and mismatched commits. The progress numerator counts actual VERIFIED gates, independent of scientific outcomes. Maintain separate counts for partial/blocked/failed/pending. Keep the 48 planned gates fixed; do not retroactively shrink the denominator to appear finished. If a campaign is redesigned, version the specification and preserve superseded requirements.

### 14.3 CI policy

- On small commits, run focused unit tests, lint/syntax checks, deterministic small-data smoke tests and manifest validation. Use explicit timeouts and narrowly scoped paths.
- Larger experiment sweeps use `workflow_dispatch` or an authorized local runtime, with bounded CPU budget and run manifests. Do not retrigger unrelated full matrices repeatedly.
- Full qualification at campaign close (where needed) and T4; verify actual job conclusions and logs. A cancelled/skipped check is not a pass. Do not change CI merely to make red checks disappear.
- Pin third-party actions to reviewed immutable SHAs where possible, minimize workflow permissions, use trusted refs, avoid secrets in logs, and do not execute untrusted PR inputs with elevated permissions.
- Record actual duration and resource budget. If GitHub Actions cannot run a campaign within allocated limits, split into independent seed batches and preserve checkpoint/artifact hashes. Avoid GPU-only requirements for core work.
- Use GitHub Actions for network acquisition or candidate release packaging if the connector cannot upload binary assets. `gh release create/upload` are release actions, not automatic permission; prepare a draft or obtain explicit user approval before publication. Verify uploaded asset SHA-256 by actual download from the target release when possible.

Suggested research package version progression (distinct from software versioning): M v1.4, N v1.5, O v1.6, P v1.7, Q v1.8, R v1.9, S v1.10, T v2.0. Use incremental evidence packages referencing prior immutable release hashes rather than repeatedly nesting every historical archive unless necessary for a portable offline bundle. Keep the v1.3 canonical archive unchanged. Do not use GitHub release tags to imply formal scientific qualification.

## 15. Adversarial and assurance qualification matrix

Every applicable campaign must address these risks:

| Threat | Falsification mechanism | Evidence needed |
|---|---|---|
| Private-state leakage | Inspect call graph and process payloads; instrument no-channel receiver; mutate private observation independently | Interface traces and chance/task-bound behavior; explicit residual risk |
| Label leakage | Canonical split checks, duplicate/isomorphic states, shuffled labels, nuisance interventions | Frozen split hashes and independently recomputed disjointness |
| Channel not causally useful | Constant, random, permutation, symbol substitution and direction ablation | Reward drops and confidence intervals or honest null result |
| Capacity mismatch | Count actual bits including metadata, compare fixed/rate-matched controls | Wire-level measured rate and resource logs |
| Memorization | Compositional holdout, new graph sizes, novel task regimes | Train vs held-out curves and exact split IDs |
| Imposed structure | Opaque-input and unstructured architecture comparisons, disclose one-hot features/grammar assumptions | Mechanism-specific ablation and limitations |
| Selection bias | Unselected populations, prospective seeds, full failure logs | All seed outcomes, no best-only averages |
| Correlated observations | Aggregate by independent seed/lineage or paired code family | Hierarchical/cluster-aware uncertainty |
| Metric circularity | Separate evaluator, replay from raw records, compare exact and task-based metrics | Independent implementation results and discrepancies |
| Numerical instability | Finite-difference or exact checks, matched-prestep comparison, actual free-run divergence tests | Distinguish local gradient agreement from trajectory replication |
| Observer overinterpretation | Blind held-out grammar evaluation, causal substitutions, ambiguity checks | Alternative explanations and confidence limits |
| Non-identifiable translation | Symmetric worlds and alternative transformations consistent with data | Witnesses and impossibility bounds |
| External independence inflation | Record canonical identity and attested dependency roots | Disjoint roots or explicitly local-only qualification |
| Novelty inflation | Current literature search and closest-mechanism comparison | Verified bibliography, bounded contribution statement |

An independent verifier must not simply import the training implementation as its oracle. Use separate NumPy/standard Python/reference algorithms where appropriate, verify against exact finite enumeration, and record common assumptions. Aether Synthesis serious-run independence requires distinct canonical provider identities and attested disjoint nonempty dependency roots. If that cannot be established, leave external independence unverified; do not claim `SYNTHESIS_WIN` or official audit completion.

## 16. Completion and continuation protocol

At each gate: recover current state → read relevant requirements → preregister hypothesis/configuration → execute pilot → repair implementation defects without hiding prior attempts → freeze confirmatory configuration → execute declared trials → independently replay/attack → classify scientific result and gate → preserve artifacts → commit and write checkpoint. Continue on verified negative outcomes. For a partially blocked gate, record blocker, attempted operations, evidence already obtained and a precise recovery action; proceed to independent work only if dependencies are not violated.

The next checkpoint must contain branch/ref and commit, baseline ancestry, gate IDs and statuses, experiment/seed/split IDs, source/evidence SHA-256 hashes, artifact paths or release refs, CI run IDs, failed attempts, unresolved contradictions, remaining resource/authority constraints, and one recomputable next action. Reconcile actual GitHub state at every new chat. If an operation's result is ambiguous, inspect the remote rather than blindly retrying. No stale evidence resurrection across branches or versions.

Provide compact user-facing progress and downloadable Markdown reports, with links to repository commits and evidence. Do not paste huge source files into chat. No promise of background execution unless an actual supported automation is scheduled; no invented completion dates. At the end of each session report what executed, what is verified, what failed scientifically, what is blocked and where to resume.

**Target scope:** 48 prospective gates, not a promise that all hypotheses will be supported. The programme is scientifically complete only when results and limitations are accurately recorded and remaining blockers disclosed. The user's explicit approval is required for merging, publishing the final release, submitting a manuscript, or changing the license.

---

## 17. Ready-to-paste starting prompt for a new conversation

> Activate Trillion Protocol.
>
> Execute the attached **Project NEURA Master Research Continuation Specification v2.0** end to end, beginning with Campaign M0 and proceeding through M–T (48 subcampaigns M0–T5) in dependency order wherever executable capabilities and resource budgets permit.
>
> Use Algorithm Foundry, Aether Synthesis — Identity-Safe Broker, Adversarial Reviewer, Assurance Kernel, Cognitive Expansion Operator v2.0, Trillion Developer++, Theorem Foundry, UCS-Pro R7 and other relevant available skills. Apply the actual skill contracts, not simulated claims of independent capability.
>
> Repository: https://github.com/SaridakisStamatisChristos/ProjectNEURA
>
> Verified historical baseline: `2b265d51c190f25ff24670db028955bb0b0115d9` on main. Historical release: `research-v1.3`. Asset: `NEURA_Research_Package_v1.3.zip`, SHA-256 `0fff0987c05933a3368f9e74f2bd40f0cc8ddea3286cde02a2abe7b732122017`.
>
> Recover the actual repository, current branch and ancestry, all historical source, reports, mathematical proofs, raw experimental evidence, archive manifests, CI and Campaign L continuation checkpoint. Create a separate research development branch from the verified baseline (or reconcile a genuine successor branch). Preserve historical archives and negative results unchanged.
>
> Begin M0 immediately. Execute real computational experiments, not conversational role-play. Preserve actual independently initialized agent states, explicit wire budgets, train/test separation, strict reward-only isolation where required, matched controls, prospectively fixed configurations, independent replay and scientific evidence. Treat a properly verified negative result as successful experimental execution, not hypothesis support. Do not manufacture results, rerun expensive historical training unnecessarily, or infer complete language, consciousness, scientific novelty or external verification from bounded experiments.
>
> Follow our core-code-first philosophy. Use scoped CI during development; run expensive qualification only where justified. Use GitHub as durable research storage, preserve compact curated evidence in commits, package raw logs/models as verified candidate assets, and keep cumulative archive history immutable. Use authorized network-enabled Work/GitHub Actions when the local environment cannot fetch required historical or published benchmark assets.
>
> Work autonomously, execute in dependency order, record all attempts and blockers, and maintain an evidence-gated continuation checkpoint after each verified increment. Do not merge to main, force-push, alter historical branches or publish a new release without my explicit approval. At every stopping point provide a compact verified progress summary and a durable handoff.
>
> The objective is discovery, not demonstration of a predetermined conclusion. Continue until the campaign programme is complete or an actual execution boundary requires a documented continuation.

