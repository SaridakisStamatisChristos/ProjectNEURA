# V4 pilot 01 • 21 December 2026

All five matched lineages did better on withheld targets when withheld objects were absent during training. The average difference was +9.30 percentage points. Familiar accuracy fell 11.05 points. This is exploratory. Changing distractors also changes the visual competition and frequency of familiar candidates. The experiment cannot assign a unique cause to the original failure.

| Training | Familiar | Held out | Held out shuffled | Familiar texture inversion | Held out texture inversion |
|---|---:|---:|---:|---:|---:|
| Cyclic exposed | 64.22% | 3.65% | 0.39% | 23.52% | 13.03% |
| Cyclic hidden | 53.16% | 12.95% | 1.91% | 22.23% | 15.53% |
| Regular hidden | 51.16% | 9.94% | 1.15% | 15.38% | 14.65% |

Reversing the tray and changing lighting separately left all accuracy scores unchanged. Inverted texture results are a sensitivity check only. The shuffled diagnostic was added after the initial scoring code. Uniform random choice is 2.50%. The new setup changes tray size and training length relative to Series 01, so compare only within the pilot. No language or compositionality claim.

Five seeds × three arms × 50,000 trials = 750,000 training decisions. The initial launch stopped before the first reward due to an import error (incident.log). The corrected worker zeroes gradients for absent candidates. Same seeds and plan. All training rewards were reconstructed. Independent forward equations matched all evaluation messages and actions. Order of rows in results.json and shuffle.json is 14301 through 14305. Run bash v4/replay.sh from research/NEURA_U using the Series 01 environment. Policy weights and sampled decisions are in the private bundle.

V4 remains partial. Next run a fresh 30-lineage comparison of matched trays after freezing the controls, contrasts and seeds. Keep the original V1 and V3 failures in the evidence record.
