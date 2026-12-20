# Campaign S — Cross-architecture interoperability

Eight deliberate paired queries raised accuracy to 96.29% on familiar objects with private one-to-one codes. Unadapted agents scored 12.10% against 12.50% chance. This is evidence for supervised dictionary alignment under a shared object schema. We found no evidence of spontaneous compatibility.

[Protocol](PROTOCOL.md) frozen at 5c00ea5602d053e15fdce3bf2b42e67a503d5baf. Source 48b50a6b87d5c0a8fa8acd477a3b510cec302e29. [Successful GitHub replay](https://github.com/SaridakisStamatisChristos/ProjectNEURA/actions/runs/50667754670). Run **bash research/NEURA_S/replay.sh** from the repository root with Python 3.12 and NumPy 2.3.5. Local Python 3.12.16, CPU, one OpenBLAS thread. Original generation took 29.2 seconds with parent peak RSS 36,232 KiB. Timing is descriptive.

## S0 capability ledger

Rows 0–4 are MLP, recurrent, attention, table and graph sources. Rows 5–9 repeat the order with adjacent pairs merged. Columns 0–4 follow the same architecture order with private home inverses. Each seed has 10 sender heads, 5 home receiver heads and 10 same-code controls. The latter are source-matched upper references repeated across columns. All 50 ordered cells per seed were retained. All test wires passed range checks.

| Family | Fixed representation before ridge readout |
|---|---|
| MLP | 32 tanh features |
| Recurrent | 32-state tanh recurrence over three coordinates |
| Attention | 32 features with position biases and weighted pooling |
| Table | Eight deterministic sign bins |
| Graph | Three directed path nodes with predecessor messages, 96 features |

Independent model streams and private code permutations share an eight-object training set. Senders fit 128 noisy cases. Receivers fit eight exact local wire inputs. These are small fixed-feature models. The same objects recur in new instances. Paired teaching supplies the home token. Active selection covers each object once per cycle. Passive sampling with replacement can reuse a rendering within a block. Logical costs per trial are 9 bits active (request plus both symbols), 6 passive, and 7 for reward (source, guess, success). Excludes framing, initialization and audit snapshots. The reward process resets per pair and locks its first successful guess per token.

## Preregistered results

Each sample averages 20 unlike-architecture bijective pairs per seed. Five pilots per cohort excluded. Confirmations 11111–11130 for S1–S4 and 11211–11230 for S5. Conditions run together per seed. Effects and percentile intervals in percentage points, 10,000 seed resamples. One-sided exact sign tests with Holm correction across five comparisons, positive lower bound and minimum five-point effect.

| Gate and contrast | Effect | 95% interval | Positive seeds | Adjusted p | Outcome |
|---|---:|---:|---:|---:|---|
| S1 identity − chance | −0.40 | −1.77 to 1.00 | 6/20 | .9793 | Unsupported |
| S2 active − passive at eight | 29.85 | 28.39 to 31.23 | 20/20 | .00000477 | Supported |
| S3 active eight − unpaired | 84.23 | 82.34 to 86.11 | 20/20 | .00000477 | Supported |
| S4 accepted and correct, moderate noise, active eight − identity | 71.38 | 69.67 to 73.06 | 20/20 | .00000477 | Supported |
| S5 fresh active eight − identity | 85.70 | 84.09 to 87.23 | 20/20 | .00000477 | Supported |

### Efficiency and ambiguity

| Trials | Active % | Passive % | Reward % |
|---:|---:|---:|---:|
| 1 | 22.59 | 23.00 | 13.43 |
| 4 | 54.00 | 46.92 | 17.62 |
| 8 | 96.29 | 66.44 | 23.90 |
| 16 | 97.85 | 86.57 | 35.97 |
| 32 | 98.09 | 96.46 | 61.67 |
| 64 | 98.20 | 97.97 | 90.17 |

Active selection pays for coverage. These are equal trial counts with different information budgets. Home-token equality at eight matched task accuracy in the first cohort. In replication identity equality was 12.06% versus 11.97% task accuracy. The same-code reference reached 98.24%. Merging adjacent pairs reduced active eight to 49.87%, close to the test-set majority oracle at 49.92%. A single symbol cannot reliably distinguish the two members.

### S3 symmetry

Rank alignment scored 12.06% versus 13.38% for a random map. For ideal balanced bijections every hidden permutation gives identical histograms. For each token and any proposed target, exactly 7! of 8! worlds agree. Conditioning on those observations leaves expected accuracy at 1/8 even for a randomized estimator. [Enumeration](results/symmetry.json) confirms one expected match. This argument assumes uniform permutations and exact symmetry. Learned senders can make mistakes.

### S4 transfer and rejection

At ±0.65 noise active joint success was 83.64% versus 12.26% unadapted. Fixed less-than and parity rules on decoded object IDs and all eight local references scored 94.66% and 92.58%. These tasks assume shared labels and rules. The scorer reconstructs a one-bit novelty flag from source observations using the frozen threshold. All far unknowns and zero overlapping unknowns were rejected, with 100% known coverage and binary Brier .25. At ±1.4 coverage fell to 20.23%, accepted accuracy to 63.06% and joint success to 12.78% (Brier .452). Rejecting 78.75% of overlapping unknowns there also rejected 79.77% of known cases.

### S5 qualification and evidence

Fresh active accuracy was 97.67%. Alternate feature calculations, least-squares fitting, scalar dictionary construction and decision replay passed. On the first pilot of each cohort, zeroing evaluation predictions left anchor fitting unchanged. Corruption checks cover adapter, reward and unpaired records. Fitting receives anchor symbols only. Reward observation is restricted by a process pipe. The scorer alone uses test truth for evaluation and the descriptive oracle. These checks cover the implemented interfaces. External independent replication remains open.

[Tests](results/tests.json), [first matrix](results/matrix11100.json), [fresh matrix](results/matrix11200.json), [first means](results/means11100.json), [fresh means](results/means11200.json) and [integer array digests](results/lineage.json) reproduce byte-for-byte locally and on CI. Private NEURA-Campaign-S.zip contains all 50 seed states and score files. [SHA256SUMS](SHA256SUMS) covers original archive members including floating-point states and logs. Regenerated timing logs need not match.
