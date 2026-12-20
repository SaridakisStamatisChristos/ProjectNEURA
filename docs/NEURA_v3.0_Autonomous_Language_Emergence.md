# Project NEURA v3.0 — Autonomous Language Emergence

Design 3.0.0 • 20 December 2026 • 6 campaigns, 36 execution gates • 0 executed

Baseline [7eea43d](https://github.com/SaridakisStamatisChristos/ProjectNEURA/commit/7eea43d368dd61765f077428ea7a08c7c5fbf596). Preserve A–T and O+ unchanged. External T1 replication stays open under v2.0. All numbers below are design choices, predictions to test or analytic controls. No v3 learning results exist.

## Central question

Can agents that receive only private observations and a shared task reward invent signals whose parts they reuse to convey meanings they have never communicated before?

Imagine a scout sees a striped triangle. Its partner must pick it out of a tray. During training they encountered striped circles and dotted triangles. They have never been rewarded for communicating a striped triangle. Can they get it right on the very first attempt? Can we change the signal so the partner chooses a dotted triangle while keeping the shape intact?

The second question matters because a jointly learned similarity code could solve the first. Later games test who did what to whom, nested relationships, clarification and transmission to new agents. A finite task can always admit a lookup solution given sufficient exposure and capacity. We can make that strategy fail on specific tests and measure the alternatives. We cannot force grammar by declaring it necessary.

## What changes from v2

| Evidence | Design consequence |
|---|---|
| [O+](../research/NEURA_O_PLUS/REPORT.md) achieved 92.5% with four tokens and 0% on an unseen pair | Hold out combinations from the start. Score the first frozen response separately from familiar performance. |
| [N](../research/NEURA_N/CAMPAIGN_N_QUALIFICATION.md) did not establish productive grammar | Require predicted effects of message edits and equal-length structural contrasts before interpreting depth transfer. |
| [P](../research/NEURA_P/REPORT.md) benefited from specified slot alignment | Remove semantic slots, prescribed token order and alignment rules from primary learners. |
| [Q](../research/NEURA_Q/REPORT.md) and [S/T](../research/NEURA_T/MANUSCRIPT.md) benefited from explicit teaching | Separate reward-only coordination, adaptation and demonstrations. Never pool them. |

## Rules for the autonomous arm

1. Initialize private agents from scratch. No natural language, pretrained representations, vocabulary meanings, dictionaries, labeled attributes, object IDs, parse trees, teacher messages or demonstrations. No identity-matched initialization, shared embeddings, synchronized random streams or cross-agent gradients.
2. Expose only each role's declared observation, received discrete symbols and terminal team score. Local policy gradients can use a private value baseline. Keep the scorer, latent factors, held-out assignments and observer models outside the training process. No auxiliary loss rewarding a preferred grammar or metric.
3. Fix the physical alphabet and charge all observable choices. Initially send exactly three symbols from four, six bits total, with no timing channel. A later variable channel must count length, silence, turn count, retries and routing. Fixed vocabulary growth refers to new uses and combinations of signals. Physical expansion is a separate intervention.
4. Reset recurrent state across independent episodes. Shuffle candidate order independently. Do not expose file order, scene keys, split identity, sender action timing, partner parameters or evaluator randomness. Test with recorded packets, fresh processes and substituted hidden metadata.
5. Freeze learners, optimizers and normalization before evaluation. No test feedback or persistent adaptation except the separately labeled adaptation arms. Analysts can fit probes on training records and choose them on development data. Lock predictions before scoring unseen cases.
6. Maintain a register of supplied structure. Perceptual biases, the reward, candidate construction, architecture and communication constraints are designed by us. Autonomy applies to the learned conventions within this environment.

## Campaign map

Each row names one execution gate and the evidence it must produce. A failed scientific prediction remains reportable. Only a completed and independently checked execution can be marked verified.

### U — Establish that the signal matters

| Gate | Experiment and required evidence |
|---|---|
| U0 | Freeze the interface, split generator, randomness scheme and scorer. Enumerate the tiny world. Certify balance, held-out exclusion, maximum wire capacity and exact no-message performance. |
| U1 | Run silent, random, memorizing and engineered compositional controls. Deliberately inject an answer leak in an isolated fixture and verify detection. Record a successful and a failed replay test. |
| U2 | Train independently initialized sender and listener with terminal reward only. Report every learning curve, symbol occupancy, collapse and exact familiar accuracy. |
| U3 | Intervene on the wire by conditional shuffle, replacement and deletion. Compare with separately trained silent policies. Primary U contrast is familiar accuracy intact minus the stronger of silent and shuffled controls per lineage. |
| U4 | Repeat with 4, 16, 64 and 256 available packets. Report efficiency and collisions against exact uniform-source ceilings. Test whether a larger alphabet promotes memorization. |
| U5 | Rebuild scores from raw actions, audit inputs, repeat with fresh rendering salts and produce an immutable set of all eligible policies for V. |

### V — Test productive recombination

| Gate | Experiment and required evidence |
|---|---|
| V0 | Commit the unseen combination plan before U training. Verify each component appears equally often in training. Record split-only and marginal-only baselines. |
| V1 | Score first responses on withheld combinations. Primary V contrast is exact joint accuracy minus the strongest preregistered shortcut control per lineage. |
| V2 | Learn a train-only map from message changes to predicted changes in listener choice. Permit noncontiguous edits. Score coverage as well as accuracy. |
| V3 | Apply frozen edits to unseen cases. Count success only when the intended component changes and the other stays correct. Compare with matched random edits. |
| V4 | Change textures, layout, nuisance variables and split permutations separately. Compare a new rendering of a known object with a genuinely unseen conjunction. |
| V5 | Repeat on three varying factors with held-out triples whose individual factors and pairs all occurred. Require a second generator and different network family before claiming generality beyond the first world. |

### W — Discover whether order and roles carry meaning

| Gate | Experiment and required evidence |
|---|---|
| W0 | Generate short visual events with two distinct participants, one action and reversible roles. Balance participants, positions and action frequency. |
| W1 | Train a scout to communicate an event to a listener selecting one of four clips. Include a reversed-role foil, an action foil and a participant foil. |
| W2 | Hold out ordered actor–action–patient triples. Primary W contrast is exact event selection over the stronger of an order-insensitive message model and a role-blind scene control. |
| W3 | Apply a learned role reversal edit. Predict selection of the reversed clip with the same participants and action. Compare with equal-sized random edits and ordinary playback reversal. |
| W4 | Test temporal ordering with two-event sequences containing the same event inventory in different orders. Match durations and final frames. |
| W5 | Blindly replay counterbalanced minimal pairs under new appearances and positions. Report role-binding evidence separately from evidence for sequential word order. |

### X — Test hierarchical reuse

| Gate | Experiment and required evidence |
|---|---|
| X0 | Build scenes of nested containers and objects. The sender sees a marked target in one layout. The listener must find its counterpart in a second layout using relations. Reject ambiguous targets with an independent solver. |
| X1 | Train on shallow relations at depths one and two. Randomize graph drawing, traversal and distractor size. Supply no expression tree to the primary arm. |
| X2 | Test new arrangements at familiar depth. Use foils with the same entities and relation counts but different attachment. |
| X3 | Freeze models and test depths three and four separately. Primary X contrast uses the worse depth against the stronger of a bounded local-pattern model and a flat relation-count model. |
| X4 | Predict the result of exchanging a learned message fragment for an alternative subtree. Score the intended referent, preservation of unrelated relations and failure to parse. |
| X5 | Replicate on a different relation family with matched message lengths and scene sizes. Compare a supplied stack controller as a labeled positive control. Report only the tested depth range. |

### Y — Test spontaneous repair and cultural transmission

| Gate | Experiment and required evidence |
|---|---|
| Y0 | Create ambiguous partial views and private listener clues. Ensure some cases benefit from feedback and others do not. Compute an oracle value of clarification. |
| Y1 | Permit an unconstrained discrete reply and another sender turn. Assign no token the meaning of a question or acknowledgement. |
| Y2 | Compare interaction against equal-total-bit one-way transmission, dummy replies and replayed replies. Primary Y contrast is success against the best matched control, including all turn costs. |
| Y3 | Intervene on a reply while keeping the initial message fixed. Test whether the follow-up selectively resolves the listener's actual ambiguity. |
| Y4 | Replace one quarter of a twelve-agent population at each of four stages. Newcomers receive only ordinary play and team scores. Compare with reset populations and shuffled partners. |
| Y5 | Introduce new distinctions in successive stages. Measure acquisition time, reuse, loss of prior distinctions and transfer to strangers before and after a fixed interaction budget. Separate convention drift from growth. |

### Z — Challenge the strongest claims

| Gate | Experiment and required evidence |
|---|---|
| Z0 | Freeze the claims, evidence inventory, negative findings and replication targets before opening new seeds. Include V1 even if all earlier studies were negative. |
| Z1 | Repeat V1 on fresh populations using a separately implemented generator and evaluator. Repeat the strongest higher-level result under a selection rule frozen at Z0. |
| Z2 | Attack explanations with an unrestricted packet lookup, similarity retrieval, local sequence models, split-prior prediction and metadata-only policies. Match resources and expose residual mismatches. |
| Z3 | Measure sensitivity to architecture, compute, alphabet and training distribution. Report which changes destroy the effect. Preserve nulls and collapsed populations. |
| Z4 | Supply an implementation-free protocol to an independent replicator. Require separate authorship, environment and dependency records, raw results and disclosed deviations. Otherwise keep this gate partial. |
| Z5 | Reconcile every claim with its evidence, reproduce the package on Linux and Windows, and prepare a manuscript with limitations. No automatic release, submission or merge. |

## First experiment • U0–U3 and V0–V3

**World.** Generate eight silhouettes crossed with eight surface patterns. Render independent views with randomized position, lighting and orientation, checking that silhouettes and patterns remain distinguishable. The sender sees one image. The receiver sees a randomly permuted tray of all 64 images and must pick one. Candidate views are generated independently of the target. During training the receiver sees withheld objects only as distractors. This tests unseen target combinations, not wholly unseen visual objects. Add a second tray regime in V4 where withheld objects never appear during training and compare matched tray sizes. State exactly what was exposed.

**Split.** For each lineage draw independent permutations a and b of 0 through 7. Assign pair (x,y) by d = (a[x] − b[y]) mod 8. Train on d ≥ 3, develop on 2 and seal 0 and 1 for evaluation. This gives 40/8/16 targets with 5/1/2 examples of each component respectively. Both dimensions can be changed independently to another withheld target. Use independent rendering seeds throughout. Use new randomized regular holdout graphs in V4 to test dependence on cyclic construction.

**What chance means.** A random tray index gets 1/64. A receiver told the test support but given no informative packet can achieve 1/16 on uniformly sampled test targets. A decoder given the support and one true attribute can achieve 1/2. For N uniform possibilities and M distinguishable packets, at most min(1,M/N) can be identified without other information. Use N=40 for familiar trials and N=16 for withheld trials. These are separate conditional ceilings. The engineered upper control relays a mixed-radix pair index through six bits to a privileged decoder. It tests the scorer only.

**Learners.** Start with separate small convolutional image encoders, a recurrent categorical sender and a recurrent packet reader scoring each candidate with a shared per-candidate function. No coordinate-specific heads. Sample both agents' actions in training with independent randomness. Optimize each log probability times its own stopped reward advantage. Reward is one for exact choice and zero otherwise. Use a fixed final checkpoint and deterministic evaluation with a declared tie rule. Count all training events and parameters. The sender has three quaternary decisions, which do not directly correspond to the two eight-valued attributes.

**Budgets.** CPU-first pilot at 50,000 episodes per lineage per trained arm, five pilot lineages. Test feasibility on one lineage first. Freeze optimizer, batch size, entropy schedule, wall-clock estimate and numerical tolerances before confirmation. Default confirmation uses 30 new lineages, 200,000 episodes each per trained arm. Reuse the same frozen primary pairs for U and V. Score 64 independent renders per target, or 2,560 familiar and 1,024 held-out decisions per lineage. Do not tune on any confirmation outcomes. If pilots fail to learn, diagnose familiar perception with a privileged supervised control and communication with an engineered protocol. Change one factor per new version before fresh pilots. Preserve failed attempts.

**Shortcut panel.** Compare against a separately trained single categorical 64-message sender with identical information budget, a training-image nearest-neighbor sender replaying the nearest recorded packet, a receiver using training packet frequencies and candidate similarity, the silent and shuffled controls, and the 50% privileged one-attribute ceiling. Give no baseline test labels. Compute the maximum score per lineage, including the analytic ceiling, before differencing. The high threshold is deliberate. Report weaker successes separately. At U3 shuffle complete packets independently across uniform targets within blocks, allowing accidental matches. Use a constant valid packet for deletion and record its frequency.

**Causal edits.** On training records alone collect pairs differing in exactly one attribute. Fit a small table of symbol substitutions indexed by changed attribute and old/new values. Select among one-, two- and three-position edits on development cases. Never look up the destination test packet. Freeze the table before test. For each withheld target attempt both single-attribute changes to its two held-out neighbors. Score all requested edits including abstentions and initially wrong cases as failures. Require the original choice correct, the new choice exact and the edited packet different. Match random edits on number of changed positions and compare with replay of an unrelated packet. Also report success on the subset initially correct. A failed edit probe cannot exclude distributed structure.

## Decisions and sequencing

- **Execution order.** U0 and V0 first, then U1, U2 and U3. Freeze and retain all policies before accessing V tests. Finish U4–U5 and V1–V5. W and X need certified interfaces and solvable positive controls. Y can use the simplest world with reliable signaling. Z audits all outcomes. A negative scientific result permits later diagnostic work. A leakage or scoring failure invalidates dependent evidence until repaired.
- **Evidence ladder.** Communication requires U3. Productive recombination requires U3, V1 and V3. Role binding requires W2 and W3. Bounded hierarchical reuse requires X3, X4 and X5. Interactive repair requires Y2 and Y3. Transmission requires Y4 relative to both controls. Report these as distinct claims. No sum of gate counts establishes language, recursion at unbounded depth or intelligence.
- **Decision rule.** Use paired lineage means, one vote per independently trained population. For each declared directional accuracy gain require at least 10 percentage points in the mean, a positive lower bound of a two-sided 95% percentile bootstrap over 10,000 paired lineage resamples and a one-sided exact sign test with Holm adjustment at .05. Omit ties only from the sign test. Treat U3, V1, V3, W2, W3, X3, X4, X5, Y2, Y3 and Y4 as one planned family. Reserve p=1 for unrun tests. Label early decisions provisional. For co-required comparisons use the worst paired contrast. For V3, W3 and X4 also require at least 50% absolute joint edit success. These are project thresholds. They do not define language universally.
- **Replication.** Z1 uses fresh splits and seeds and a separate two-test Holm family. Choose the most advanced supported structural claim in order X, W, V3, then U3, retaining V1 independently. Preserve null findings and report selection explicitly. Z4 external independence cannot be satisfied by rerunning our code on another OS.
- **Resources.** Use CPU smoke tests on pull requests, opt-in training jobs and immutable outputs. Estimate total compute and storage from measured pilot throughput before expanding. No automatic expensive sweep. No pretrained model or external API required.
- **Freeze before training.** This is a design document. Each campaign still needs a versioned protocol with exact seed streams, data generator, model sizes, solver, control budgets, power assessment, exclusion policy, test contrasts and stop conditions. Use disjoint pilot and confirmation seeds. A sealed split must never drive model selection. Failed runs, including collapse, stay in the ledger.
- **Deliverables.** Save code revision, environment lock, split hashes, train and evaluation traces, actual packets, checkpoints, intervention tables, per-lineage scores, resource totals, failure log, independent scorer and archive digest. Track execution status separately from evidence for each scientific claim.

## First implementation ticket

Create research/NEURA_U with a deterministic generator, isolated role interfaces, a fixed-packet transport, a reference scorer and executable split tests. Create research/NEURA_V with the blind holdout manifest generator. Require two implementations to agree on all 64 targets, prove tray permutations leave the scorer invariant, reject malformed packets and verify that an intentionally contaminated fixture fails. Stop before training if any check fails. No historical checkpoint is a training input.
