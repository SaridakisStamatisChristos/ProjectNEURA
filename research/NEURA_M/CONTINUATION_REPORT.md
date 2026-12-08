# Project NEURA — Campaign M continuation report
## Execution status
- Baseline: `2b265d51c190f25ff24670db028955bb0b0115d9`
- Research branch: `research/campaign-m-t`
- Frozen checkpoint commit: `af8cc2b154bb82c90c19ed7744062a56e6c26666`
- Historical release: `research-v1.3`
- Verified gates: 6/48 (M0–M5); 42 pending (N0–T5).
- Execution of this campaign is qualified within the recorded scope. It is not a demonstration of a complete machine language.
- No merge, force-push, license change, historical release modification, or new release publication.
## Findings
| Gate | Execution | Scientific outcome and boundary |
|---|---|---|
| M0 | VERIFIED | 4 nested original archive hashes and CRCs, 869 manifest entries, 200 curated byte matches. No new scientific hypothesis tested. |
| M1 | VERIFIED | Bounded support: engineered perfect positional family +33.75 pp four-anchor exact task benefit, 95% CI +24.0625 to +43.125 pp, Holm p=0.000061035. Selected historical pairs descriptive +34.0625 pp; other families did not establish general benefit. |
| M2 | VERIFIED | NOT_SUPPORTED: learned dialogue vs one-way modular -2.8125 pp, adjusted p=.162323; pair-equality +5 pp, p=.109627. Fixed queries are engineered; exact expectation is centralized. |
| M3 | VERIFIED | NOT_SUPPORTED: graph curriculum -6.737 pp, Holm p≈.00000763; set +.774 pp, p≈.347. Predicate outputs supplied; not graph reconstruction. |
| M4 | VERIFIED | NOT_SUPPORTED: matching noise-aware training categorical -2.9958 pp (Holm p≈.00000381), quantized latent -.9020 pp (p≈.00165). Quantized latent scales better under fixed training budget, unequal parameter/compute counts. |
| M5 | VERIFIED | Initial all-symbol primary comparison NOT_SUPPORTED (8/9 published rounded metrics); all 9 upstream/reference comparisons agree. Post-hoc zero exclusion explains Lang2 BOSDIS .1006954 vs .13, gives .13426055. All 9 published values reproduced under that convention. Fresh M1/M3/M4 raw artifact checks and independent reference replay PASS. |
## Mathematical result
The restricted greedy entropy-selection theorem proves that 49 available states of the 64-state, three-position, four-symbol product space suffice for four-anchor identification for every tie breaking; an explicit 48-state counterexample establishes sharpness for this greedy rule. See GREEDY_ANCHOR_THEOREM.md and its finite certificate. The maximum-orbit greedy base algorithm itself has prior art (Blaha 1992, DOI 10.1016/0196-6774(92)90020-D); novelty of the exact threshold is unresolved. Proof is checkable, not proof-assistant verified.
## Executed study sizes
- M1: 25 pilot + 110 confirmation pair cases; 409,600 fresh training events, repeated historical pairs not independent.
- M2: 80 pilot + 320 confirmation runs; 8,064,000 sampled training events, 1,152,000 exact-expectation exposures, 21,888,000 enumerated paths.
- M3: 80 pilot + 320 confirmation runs; 9,216,000 training feature exposures, 147,456,000 exact message evaluations; 1,434 canonical records.
- M4: 150 pilot + 600 confirmation learned runs, and 750 engineered controls; 5,760,000 training events, 16,406,400 frozen evaluation replays.
- M5: three published handcrafted languages, nine numerical metrics and separate exploratory diagnostic; replay is not new independent training.
These are heterogeneous units, not counts of independent scientific replications.
## Evidence / CI
- M0: https://github.com/SaridakisStamatisChristos/ProjectNEURA/actions/runs/48168192842
- M1: https://github.com/SaridakisStamatisChristos/ProjectNEURA/actions/runs/48169445358 ; https://github.com/SaridakisStamatisChristos/ProjectNEURA/actions/runs/48170308992
- M2: https://github.com/SaridakisStamatisChristos/ProjectNEURA/actions/runs/48172156249 ; https://github.com/SaridakisStamatisChristos/ProjectNEURA/actions/runs/48172859324
- M3: https://github.com/SaridakisStamatisChristos/ProjectNEURA/actions/runs/48174157939 ; https://github.com/SaridakisStamatisChristos/ProjectNEURA/actions/runs/48174505232
- M4: https://github.com/SaridakisStamatisChristos/ProjectNEURA/actions/runs/48175617338 ; https://github.com/SaridakisStamatisChristos/ProjectNEURA/actions/runs/48176015802
- M5 primary job failure preserved, replay job passed: https://github.com/SaridakisStamatisChristos/ProjectNEURA/actions/runs/48177212017 ; diagnostic passed: https://github.com/SaridakisStamatisChristos/ProjectNEURA/actions/runs/48177574819
- Evidence ledger and raw artifact IDs/digests/expiration: `research/NEURA_M/evidence_ledger.json` and `research/NEURA_M/checkpoint.json`.
- 11 raw evidence artifacts total 572,379,843 bytes at checkpoint. Retention expires March 8, 2027; durable archive must be made before expiry. Curated records and manifests are committed. No new release was authorized.
## Reproducibility and limitations
The local sandbox lacked GitHub DNS access; repository operations used the authenticated connector and actual scoped GitHub Ubuntu CI. Core numerical runs pinned NumPy 2.3.5. EGG v1.0 MIT, commit ed1f587d1ed0ef2c3a1d771ccd63027376dc9b2c, used Python 3.11.18/Torch 2.5.1+cpu/NumPy 1.26.4/SciPy 1.12.0/editdistance 0.8.1. Original requirements were not fully pinned. Published reference: Chaabouni et al., ACL 2020, DOI 10.18653/v1/2020.acl-main.407, Table 4. No full paper learned-agent experiment reproduced. No Windows run, formal proof-assistant certificate or external independent scientific team qualification. The named skills were used as guidance; there is no attestation of distinct independent providers/dependency roots. Same-host and fresh-runner references verify selected numerical/semantic properties, not independent full optimizer trajectories. M1 paired anchor labels, M2 engineered observation/query interface, M3 supplied graph/set features and predicate semantics, M4 supervised receiver and fixed budget/noise model are explicitly bounded. Pilot/confirm split and seed choices were prospective engineering decisions within the specification.
## Continuation prompt
Activate Trillion Protocol. Recover the Project NEURA Master Research Continuation Specification v2.0 and `research/campaign-m-t` at or descended from checkpoint `af8cc2b154bb82c90c19ed7744062a56e6c26666`. Verify baseline ancestry, the actual 48-gate ledger and raw artifact inventory. M0–M5 are VERIFIED execution gates with bounded positive and negative outcomes; do not rerun them unnecessarily. Begin N0, typed expression semantics and systematic holdouts, then N1–T5 sequentially in dependency order. Use evidence-gated R7 orchestration and the requested research/assurance skills. Preregister hypotheses/seeds/splits; preserve all results, matched controls and independent reference verification. Use scoped CI. Do not prescribe message grammar in emergence arms. Keep all work on the separate research branch; do not merge to main or publish a release without explicit approval. Preserve historical release and all negative results. External scientific independence remains unqualified. Archive raw evidence before expiration.
