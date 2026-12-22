# NEURA v4 • Optional communication

Three pairs of societies continued from the original dialogue checkpoints. Each pair began with identical weights and memories. The only training difference was whose harvest the reply policy used as reward. In every pair, agents kept asking when uninformed but answered much less often under individual incentives.

## Evaluation after 6,000 additional training days

Each column pools 48,000 agent-days per condition, from 16 agents in each of three populations over 1,000 days. These are three paired populations. Days and agents are correlated.

| Optional communication | Requester's harvest rewards reply | Scout's own harvest rewards reply |
|---|---:|---:|
| Asked when location hidden | 99.40% | 98.60% |
| Asked when location visible | 23.35% | 25.44% |
| Sent at earliest tick among requests | 88.88% | 72.45% |
| Accepted into inbox among requests | 86.03% | 70.82% |
| Chose reply among eligible inboxes | 97.64% | 22.37% |
| Received nonempty reply among uninformed agents | 86.04% | 15.43% |
| Requests / nonempty replies | 33,024 / 27,014 | 33,198 / 5,109 |
| Harvest success, all agents | 67.61% | 53.80% |
| Harvest less contact costs, units per agent-day | 0.6010 | 0.4901 |
| Silent harvest, units per agent-day | 0.4941 | 0.4962 |

Under individual incentives the small harvest gain over silence failed to cover message costs on average. Reply choices fell from 65.28% in the first 500 training days to 22.91% in the last 500. With requester-based rewards they rose from 72.96% to 97.34%. These trends do not establish an equilibrium.

## Correct location when hidden

| Intervention | Requester reward | Individual reward |
|---|---:|---:|
| Learned choices | 85.44% | 35.87% |
| Random peer, same timing policies | 76.85% | 35.01% |
| Compulsory schedule, learned peer | 81.80% | 68.31% |
| No contact | 25.01% | 25.49% |
| Reply content suppressed | 25.01% | 25.49% |
| Reset only new choice policies | 46.56% | 46.51% |

In a descriptive follow-up, the 16 senders' most frequently contacted peers covered 15 different recipients in each cooperative society and 8, 10 and 11 in the individual societies. Multiple requests can compete for one inbox. Spreading requests across peers reduces that contention. The choices do not establish friendships or reciprocity.

| Population | Reply choice, requester / individual | Hidden accuracy, requester / individual |
|---|---:|---:|
| 40701 | 97.98% / 19.09% | 82.92% / 33.91% |
| 40702 | 96.73% / 22.15% | 87.49% / 35.53% |
| 40703 | 98.27% / 25.51% | 85.91% / 38.15% |

## What the simulator supplies

Every day 40% visibility probability independently gives each agent the correct location for its need. Otherwise it must use a reply or guess. The environment supplies this visibility flag to the initiation policy and automatically uses visible locations. Resources move each day. Each site has three units. The earlier messages, query decoder, movement and reply networks remain frozen. Memories and reserves continue to change.

New zero-initialized policy tables learn by reinforcement. Each agent can initiate once on tick 0, 1, 2 or 3, or abstain. A separate policy chooses any of 15 peers without assigned partners. The first nonempty request wins the inbox with random tie-breaking. A recipient can decline or schedule one later reply through tick 3. Tick 3 requests have no time for a reply. Incoming and outgoing decisions are independent and can share a tick. The reply policy observes arrival time only. It cannot condition willingness on identity. The forced control schedules all requests on tick 0 and replies on tick 1, retaining inbox conflicts and possible empty messages.

A sender learns from its harvest less 0.06 per nonempty request. A scout learns from the selected client's harvest or its own, less 0.06 per scheduled response, including empty responses. A declining scout still observes the relevant outcome. Costs affect learning and net scores, not physical reserves. The net score deducts both costs once from total harvest. This setup tests optional use of existing signaling skills within a designed request/reply protocol. It does not test invention of conversation, syntax or unrestricted social behavior. No reward-free arm was run.

## Reproduction and data

Use Python 3.12.16 and NumPy 2.3.5. Run from the extracted directory. The checks reconstruct harvest accounting, inbox winners, timing and matched inputs. Each seed and arm command replays all six evaluation conditions from its checkpoint. All 36 replays matched exactly. Training ran once per branch.

```sh
python check_contact.py
python partners.py
for arm in shared individual; do
  for seed in 40701 40702 40703; do
    python check_contact.py "$seed" "$arm" || exit 1
  done
done
```

For fresh training copy the Python files and society_data and dialogue_data into a clean directory. Run the loop above with spontaneous.py in place of check_contact.py, then run the checks. The experiment refuses existing output directories.

Each contact_data subdirectory holds changed state in state.npz. Load restore(seed) then update the resulting dictionary with load(path/'state.npz'). The logs.npz arrays index day, sender and field. Fields are visibility, need, target, request tick, sampled peer, first generated mark, sent, admitted, scheduled reply tick, nonempty reply before suppression, action, win, priority and four delivered marks. Tick 4 means none. Mark 8 means stop or padding. Unsent candidate marks and peers are logged for reproducibility. Use the sent flag to count actual requests. partners.json contains directed request counts. contact.json gives full results by seed and condition. The earlier reports describe the inherited models.
