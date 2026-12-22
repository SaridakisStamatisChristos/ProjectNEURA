"""Separate refusals from unanswerable requests, and help from misses."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import society
import dialogue
import spontaneous
from spontaneous import restore, COST, NEVER
from dialogue import request, interpret
from society import N, I, load, draw, listener, harvest

ROOT = Path('refusal_data')
SEEDS = tuple(range(40701, 40713))
ARMS = ('signed-merged', 'signed-aware', 'split-merged', 'split-aware')
MODES = ('free', 'erase', 'silent')
KEYS = ('when', 'who', 'reply', 'identity', 'social', 'seek')
TRAIN, TEST = 8000, 1200


def resume(seed, arm):
    d = restore(seed)
    d.update(load(spontaneous.ROOT/f'{seed}-individual'/'state.npz'))
    k = 2 if arm.startswith('split') else 1
    d.update(last=np.zeros((N, N, k)), rep=np.zeros((N, N, k)),
             social=np.zeros((N, 2*k)), seek=np.zeros((N, 2*k)), identity=np.zeros((N, N)))
    for key in KEYS:
        d['trace_'+key] = np.zeros_like(d[key])
    return d


def step(d, r, mode, learning, arm):
    """Same draws, in the same order, as reciprocity.step."""
    split, aware = arm.startswith('split'), arm.endswith('aware')
    features = np.concatenate((d['last'], d['rep']), axis=2)
    r.integers(1, N-1, N)  # Unused shuffle offsets keep the streams aligned.
    read = np.zeros_like(features) if mode == 'erase' else features
    sites = r.permutation(4)
    known = (r.random(N) < .4).astype(int)
    need = (d['reserve']/d['drain']).argmin(1)
    target = sites[need]
    counts, _, marks = request(d, need, np.random.default_rng(r.integers(2**62)))
    when, gw = draw(d['when'][I, known], r.random(N))
    z = d['who']+np.einsum('ijk,ik->ij', features, d['seek'])
    z[I, I] = -np.inf
    scout, gs = draw(z, r.random(N))
    r.integers(0, N-1, N)
    if mode == 'silent':
        when.fill(NEVER)
    sent = (when < NEVER) & (marks[:, 0] != 8)
    arrival = np.where((I[:, None] == scout) & sent, when+r.random(N), np.inf)
    client = arrival.argmin(1)
    busy = np.isfinite(arrival.min(1))
    first = np.where(busy, when[client], 0)
    logits = d['reply'][I, first].copy()
    own = read[I, client]
    logits[:, 4] += d['identity'][I, client]+(own*d['social']).sum(1)
    logits[np.arange(5) <= first[:, None]] = -np.inf
    reply, gr = draw(logits, r.random(N))
    respond = busy & (reply < NEVER)
    x = counts[client]*busy[:, None]
    x = x/x.sum(1, keepdims=True).clip(min=1)
    query, _ = interpret(d, client, x, r.random(N), True)
    loc = sites[query]
    code = ((loc*N+client)*4+query)*4+d['history']
    h = np.tanh(d['site'][I, loc]+.35*d['S'][I, code])
    words, _ = draw(np.einsum('ij,ijk->ik', h, d['speak']).reshape(N, 4, 9), r.random((N, 4)))
    words[(words != 8).cumprod(1) == 0] = 8
    accepted = sent & (client[scout] == I)
    answered = accepted & respond[scout] & (words[scout, 0] != 8)
    msg = words[scout].copy()
    msg[~answered] = 8
    action, _ = listener(d, scout, need, msg, r.random(N))
    action = np.where(known, target, action)
    priority = r.permutation(N)
    win = harvest(action, target, priority)
    if learning:
        reward = win-COST*sent-COST*respond
        delta = reward-d['base'][I, known]
        d['base'][I, known] += .025*delta
        for key in KEYS:
            d['trace_'+key] *= .90
        d['trace_when'][I, known] += gw
        d['trace_who'] += gs*sent[:, None]
        d['trace_seek'] += np.einsum('ij,ijk->ik', gs, features)*sent[:, None]
        d['trace_reply'][I, first] += gr*busy[:, None]
        d['trace_identity'][I, client] += gr[:, 4]*busy
        d['trace_social'] += gr[:, 4, None]*busy[:, None]*own
        for key in KEYS:
            d[key] += .025*delta.reshape((N,)+(1,)*(d[key].ndim-1))*d['trace_'+key]
    # The scout's record of this sender, as read before today's update.
    before = np.concatenate((d['last'][scout, I], d['rep'][scout, I]), axis=1)
    noted = sent & (accepted & (when < 3)) if aware else sent
    outcome = (np.column_stack((answered, ~answered)) if split
               else (2.*answered-1)[:, None]).astype(float)
    d['last'][I, scout] = np.where(noted[:, None], outcome, d['last'][I, scout])
    d['rep'][I, scout] += .25*noted[:, None]*(outcome-d['rep'][I, scout])
    d['episodes'][:, int(d['clock']) % 64] = np.column_stack(
        (client, x.argmax(1), query, busy & respond & win[client] & (words[:, 0] != 8)))
    d['clock'] += 1
    d['reserve'] = np.maximum(0, d['reserve']-d['drain'])
    d['reserve'][I, need] += win
    d['trust'][I, scout] += .08*sent*(win-d['trust'][I, scout])
    d['history'] = (2*d['history']+win) % 4
    d['memory'][:, int(d['days']) % 64] = np.column_stack(
        (np.where(sent, scout, -1), need, target, msg, action, win, priority))
    d['days'] += 1
    return np.column_stack((known, need, target, when, scout, marks[:, 0], sent, accepted,
        np.where(accepted, reply[scout], NEVER), answered, action, win, priority, msg,
        before)).astype('f8')


def run(d, seed, mode, arm, learning=False):
    r = np.random.default_rng([seed, 81 if learning else 82])
    return np.stack([step(d, r, mode, learning, arm) for _ in range(TRAIN if learning else TEST)])


def population(seed):
    """Train any missing earlier stage with the unchanged code, then all arms."""
    if not (society.ROOT/str(seed)/'world.npz').exists():
        society.experiment(seed)
    if not (dialogue.OUT/str(seed)/'learned.npz').exists():
        dialogue.experiment(seed)
    if not (spontaneous.ROOT/f'{seed}-individual'/'state.npz').exists():
        spontaneous.experiment(seed, 'individual')
    for arm in ARMS:
        path = ROOT/f'{seed}-{arm}'
        path.mkdir(parents=True, exist_ok=False)
        d = resume(seed, arm)
        logs = {'train': run(d, seed, 'free', arm, True)}
        np.savez_compressed(path/'state.npz', **{k: v for k, v in d.items()
            if k not in ('ask', 'read', 'S', 'L', 'move', 'site', 'speak', 'token')})
        for mode in MODES:
            logs[mode] = run({k: v.copy() for k, v in d.items()}, seed, mode, arm)
        np.savez_compressed(path/'logs.npz', **logs)
    return seed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        for seed in pool.map(population, args.seeds):
            print(seed, 'done', flush=True)
