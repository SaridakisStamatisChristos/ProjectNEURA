# NEURA v4 • Do agents return help?

**Remembered replies changed behavior. Cooperation continued to decline.** Agents could learn to distinguish people who had answered them, yet the extra communication did not pay for itself across the three societies. Learning from later harvests was unnecessary for the conditional response pattern in these runs.

## What changed when we altered one memory?

For each eligible request with prior contact in the opposite direction, we took the trained scout policy and calculated its exact probability of scheduling a reply twice. We held both identities, arrival time, policy weights and all earlier history fixed. We set the last outcome with this requester to a nonempty reply or to no reply, updating both the last event and its contribution to reputation. We also tested a neutral zero input as a diagnostic. These are policy probabilities, separate from the observed counts.

| Training | Prior nonresponse | Neutral input | Prior reply | Difference | Cases |
|---|---:|---:|---:|---:|---:|
| Delayed credit | 11.35% | 14.70% | 20.22% | +8.87 pp | 27,806 |
| Same-day credit | 7.96% | 12.71% | 20.00% | +12.04 pp | 26,946 |
| Delayed, history hidden from social choices | 17.27% | 17.27% | 17.27% | 0 pp | 27,718 |

For delayed credit, 43 of 48 agents had a positive fitted response to this change. Population effects were +5.41, +10.53 and +10.43 points. In actual exchanges scouts answered 24.46% of eligible requests from previous responders versus 10.50% from previous nonresponders. The observed comparison mixes differences in identities and timing. The controlled comparison above isolates the immediate effect of the memory inputs.

A response means a message came back. Its accuracy is not part of this label. A missed reply can result from congestion, late arrival, empty output or refusal. No agent can directly tell which occurred. The signed history features associate positive and negative outcomes with opposite changes in refusal scores. Learning to suppress replies after frequent misses can also raise the predicted response to a positive record. The experiment cannot establish deliberate repayment, planning, or an understanding of reciprocity.

## Did society benefit?

| Measure | Delayed | Same-day | History hidden |
|---|---:|---:|---:|
| Reply choice, first 500 training days | 21.45% | 21.58% | 20.81% |
| Reply choice, last 500 training days | 12.35% | 9.15% | 17.60% |
| Reply choice, evaluation | 11.72% | 8.89% | 17.20% |
| Requested when uninformed | 98.56% | 98.44% | 98.45% |
| Chose right site when uninformed | 30.94% | 29.18% | 33.88% |
| Harvest per agent-day | 0.5141 | 0.5064 | 0.5266 |
| Net after communication costs | 0.4712 | 0.4654 | 0.4823 |
| Net under silence | 0.4925 | 0.4915 | 0.4909 |

For delayed credit, disabling the two history inputs only at reply time raised the response rate to 17.17% and net payoff to 0.4825. Shuffling peer records at reply time yielded 11.78% and 0.4707. Partner selection continued to use true records in these interventions. The shuffled result suggests that the specific matching of histories to requesters mattered little to aggregate payoff here. Each delayed-credit population earned less after costs than its own silent control.

## Design and scope

Each of the three individual-incentive checkpoints at day 33,000 was copied into three arms. Earlier language skills were learned with cooperation incentives. Only the current experiment and its immediate individual-reward predecessor exclude rewards for another agent's harvest. The agents start with existing contact habits and empty new private histories. The experiment tests recovery from declining cooperation.

The simulator retains optional initiation, 15 possible peers, one first-arrival inbox, four ticks, private visibility with probability 0.4, and frozen signaling networks. An eligible request won the inbox before tick 3. Each agent can use requester identity, the last outcome (+1 or −1, initially 0) and an exponentially weighted personal reputation estimate with update weight 0.25. Only actual outgoing requests update these private records. There is no public score. New coefficients start at zero. Agents learn separate coefficients for partner selection and refusal. No rule forces repayment. The history-hidden arm retains identity and the earlier decoder's episodic memory but hides both new inputs from partner and reply decisions.

The sole reward is own harvest minus 0.06 for a sent request and 0.06 for a scheduled reply. Costs enter learning and net payoff, not physical reserves. Policy gradients use a visibility-conditioned baseline and eligibility traces decaying by 0.90 per day or zero for same-day credit. Delayed credit lets future outcomes reinforce earlier actions. It does not supply a planning model.

Nine runs of 8,000 days with 16 agents yield 1,152,000 training agent-days. Four evaluation modes of 1,200 days yield 691,200 evaluation agent-days. Matching random streams preserve visibility and priorities across modes while histories and reserves evolve. There are just three independent starting populations, with one run per arm for each. The 36 evaluation replays matched exactly. Independent checks reconstructed private histories, inbox winners, timing and harvest accounting. Training was run once per branch.

## Reproduce

Use Python 3.12.16 and NumPy 2.3.5 in the extracted directory.

```sh
python check_reciprocity.py
python diagnostic.py
for arm in delayed myopic blind; do
  for seed in 40701 40702 40703; do
    python check_reciprocity.py "$seed" "$arm" || exit 1
  done
done
```

For fresh training copy the Python files and society_data, dialogue_data and contact_data into a clean directory. Run the loop with reciprocity.py in place of check_reciprocity.py, then run the checks. The experiment refuses existing output directories.

Each reciprocity_data directory contains logs.npz and state.npz. Restore with d = resume(seed) followed by d.update(load(path/'state.npz')). The first 17 log fields follow SPONTANEOUS.md. The final two fields are the scout's true prior outcome and reputation for the sender before today's update. Filter by admission and timing before interpreting responses. reciprocity.json includes each seed, pooled results and controlled probabilities. diagnostic.json contains the additional neutral comparison.

A useful follow-up would separate unanswered requests due to congestion from explicit declines and encode positive and negative histories independently. That would test whether the same behavior survives without opposite effects built into the signed input representation.
