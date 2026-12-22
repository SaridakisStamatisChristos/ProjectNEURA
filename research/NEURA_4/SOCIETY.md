# NEURA v4 society pilot

Can a population invent signals that help its members obtain scarce resources? Before running, fix three independent populations (seeds 40701–40703), each with 16 persistent agents and 12,000 days of online learning. Start from random weights. Keep the earlier experiments unchanged.

Each day agents seek their most depleted resource among food, water, medicine and fuel. Supplies move among four sites and each site has three units. Successful harvests replenish individual reserves, which drain daily. Every agent both scouts for a peer and chooses where to forage. A scout gets the location needed by its partner. The forager sees only its needs, history, partner identity and received message. The two policies have separate observations. Partners rotate with a bias toward past success. Messages use eight arbitrary symbols, a stop choice and a daily bandwidth of four symbols. Silence is allowed. No message dictionary or target utterance is supplied.

Agents learn from harvest outcomes. The scout benefits from its partner's success and the forager from its own. Partner selection, scarcity, observation rules and incentives are designed into the environment. The experiment asks whether useful signals arise inside those rules.

Freeze weights at day 12,000. Run 2,000 more days from the same checkpoint in each of three conditions using matching random inputs. Compare intact communication to silence and to scrambling the messages among recipients. Primary measure is successful harvests per agent-day. Report correct site choices before contention, hunger, message use and a separate test on uniformly selected partners. Also compare interventions on identical daily states to isolate immediate effects from changes in the population's needs.
