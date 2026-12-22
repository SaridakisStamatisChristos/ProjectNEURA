# NEURA v4 society pilot

Can a population invent signals that help its members obtain scarce resources? Before running, fix three independent populations (seeds 40701–40703), each with 16 persistent agents and 12,000 days of online learning. Start from random weights. Keep the earlier experiments unchanged.

Each day agents seek their most depleted resource among food, water, medicine and fuel. Supplies move among four sites and each site has three units. Successful harvests replenish individual reserves, which drain daily. Every agent both scouts for a peer and chooses where to forage. A scout gets the location needed by its partner. The forager sees only its needs, history, partner identity and received message. The two policies have separate observations. Partners rotate with a bias toward past success. Messages use eight arbitrary symbols, a stop choice and a daily bandwidth of four symbols. Silence is allowed. No message dictionary or target utterance is supplied.

Agents learn from harvest outcomes. The scout benefits from its partner's success and the forager from its own. Partner selection, scarcity, observation rules and incentives are designed into the environment. The experiment asks whether useful signals arise inside those rules.

Freeze weights at day 12,000. Run 2,000 more days from the same checkpoint in each of three conditions using matching random inputs. Compare intact communication to silence and to scrambling the messages among recipients. Primary measure is successful harvests per agent-day. Report correct site choices before contention, hunger, message use and a separate test on uniformly selected partners. Also compare interventions on identical daily states to isolate immediate effects from changes in the population's needs.

## Results

The three populations completed 576,000 agent-days of training in total. Harvest rates rose from 30.91% during the first thousand days to 70.07% during the last thousand. Each test condition covers 96,000 agent-days. These observations are correlated within each of three independent populations.

| Condition | Correct site | Harvest |
|---|---:|---:|
| Intact messages | 99.73% | 69.99% |
| Silence | 24.88% | 24.45% |
| Scrambled delivery | 27.32% | 26.66% |
| Random cycle of partners, intact messages | 99.76% | 70.10% |

Harvest rates with intact messages were 69.93%, 70.22% and 69.83%. Site capacity limits total harvest to at most 75% of agents per day. On identical intact-world daily states, replacing each message with silence gave 24.71% harvest and permuting messages gave 27.55%. Running out of any resource was never observed during primary evaluation, even under silence, because agents had accumulated reserves.

## Additional tests after seeing the results

Starting the trained populations with just one unit of each resource for 500 days, at least one reserve was empty after 0% of agent-days with communication, 40.52% with silence and 29.67% with scrambled messages. Depletion does not kill agents.

On recorded intact inputs with new matched action draws, listeners reached 99.73% site accuracy. Keeping only the first symbol gave 75.82%, and reversing the transmitted symbols gave 35.17%. Using another population's listener weights at the same identity indices gave 25.86% across six directed exchanges (range 5.75–36.87%). These tests suggest local conventions. Position-specific weights make the order test insufficient evidence of syntax.

In population 40701 the most frequent complete messages per site were [5], [1,3,4,4], [0,7] and [4,1]. These were alternatives among many messages. No symbol meanings were assigned. Only four locations are relevant, so a four-entry code can solve the communication problem. The task provides no evidence for open-ended language, social institutions or self-chosen goals.

## Implementation and evidence

Each agent owns 543,744 trainable parameters across two tanh policies. They use sparse context embeddings and independent sampled actions. Only selected embedding rows receive updates. The speaker sees site, client ID, requested resource and its own last two harvest outcomes. The listener sees scout ID, its need, its previous harvest outcome and delivered symbols. A common reward baseline per citizen tracks its harvest probability. The speaker update uses its client's advantage and the listener uses its own. The policies have separate input paths, with no transfer of the scout's observation into its own action. Messages have four independently sampled positions, truncated at the first stop. The environment supplies the partner's request automatically.

Each agent keeps individual drain rates, reserves, two outcome bits, a trust estimate per partner and a rolling 64-day log. Trust and recent outcomes inform decisions. The full log is retained for inspection without direct neural retrieval. Each day the environment draws four random cycles and usually chooses the cycle with highest total trust, exploring the first cycle 25% of the time. This matching rule is external. Random-cycle evaluation always uses the first cycle. These partners may have met during training. Priority breaks ties at each site. Depleted reserves are floored at zero before harvest. Policy weights freeze for evaluation while trust, history and reserves continue to change.

The evidence archive includes world.npz (weights, identities by array index, reserves and memory), train.npy and tests.npz for each seed. Log columns are scout, need, target site, four symbols (8 marks stop or padding), selected site, harvest, priority rank and depleted flag. Intact tests append the silent and scrambled harvests from identical states.

## Run locally

Use Python 3.12.16 and NumPy 2.3.5 in the experiment directory. With the evidence archive run the following commands. Resumption creates a new directory using a fresh random stream and preserves the original checkpoint.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python society.py --replay
python check_society.py
python probe_society.py
python resume_society.py society_data/40701 next_world --days 1000
```

For fresh training run python society.py in a clean directory containing the four Python files. Run the check and probe scripts afterward to generate results. Numerical differences can affect stochastic trajectories. The GitHub workflow covers earlier v4 regressions. The society checks and replay were run locally.

[Primary data summaries](society.json) · [Additional tests](society_probes.json) · [Simulation](society.py) · [Checks](check_society.py) · [Probes](probe_society.py) · [Resume](resume_society.py)
