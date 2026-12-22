# How much does partial credit help?

**All 30 matched pairs reconstructed more unseen objects with partial credit.** Complete first-choice success was 10,967 of 30,720 (35.70%) versus 1,851 (6.03%). The mean paired difference was 29.67 percentage points, 95% paired bootstrap interval 27.50 to 31.83, two-sided exact sign p = 1.86 × 10⁻⁹. The unit of inference is the seed pair. The planned primary criterion passed. See MATCHED.md (2b129ae) and the scoring lock (342785a).

| Frozen test | Partial | Exact only |
|---|---:|---:|
| Familiar properties | 81.72% | 46.57% |
| Unseen properties | 81.28% | 46.47% |
| Unseen properties after message shuffle | 12.67% | 12.54% |
| Complete unseen object | 35.70% | 6.03% |
| Complete unseen object after message shuffle | 0.046% | 0.020% |
| Selective single-symbol edit | 40.91% | 20.42% |
| Random edit | 1.93% | 1.57% |
| Correct starting object and selective edit | 16.10% | 1.73% |
| New listener after practice, property accuracy | 80.14% | 15.61% |
| Reassigned packet control | 13.04% | 12.77% |
| Pairs passing A, B, C, D respectively | 30, 30, 30, 30 | 30, 30, 27, 0 |

Exact-only learners still transferred information. They received positive feedback on average 2,233 times per 100,000 attempts versus 96,564 with partial credit. Reward sparsity and reward content both change. The comparison does not isolate a unique cause or establish what would happen under longer training. The original additive policies and factorized inputs and outputs remain. A selective edit can preserve earlier errors. Just 197 partial and six exact-only unseen trials had messages absent from sampled training traffic. Of these, 146 and zero were fully correct. The strongest claim concerns new objects.

## Exploratory listener crossover

After observing the planned results we changed only the new listener's reward while keeping the sender fixed, initialization and draws matched. Each cell reports unseen property accuracy after 10,000 familiar interactions.

| Sender training | Listener partial | Listener exact |
|---|---:|---:|
| Partial | 80.14% | 18.03% |
| Exact | 56.40% | 15.61% |

Both codes benefited from partial feedback during listener training. The original D contrast combined both learning phases. This follow-up reuses the same seeds and is descriptive. No grammar or independent replication claim.

## Evidence

Six million paired training decisions, 1.2 million planned listener decisions including controls and 600,000 exploratory listener decisions. No exclusions. Each paired.json entry contains both arms. Audit counts are exact hits, greedy-novel trials and hits, sampled-novel trials and hits. In crossover.json each key names the sender's training condition with the listener on the opposite reward. Rows follow seed order.

From the extracted NEURA_4 directory with Python 3.12.16 and NumPy 2.3.5, set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1. Run python replay_matched.py and python crossover.py to rescore archived evidence. For full retraining run python matched.py train first and python matched.py score afterward. Scores and arrays are checked against saved files. Numerical stacks may diverge during optimization. CI checks the pilot, all paired statistics and a matched training and crossover fixture.
