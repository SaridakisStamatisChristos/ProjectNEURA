"""Run from NEURA_4 with OPENBLAS_NUM_THREADS=1."""
import json
from pathlib import Path
import numpy as np
from pilot import ALL, Agent, Policy, features, greedy, rng, save, split
from measure import checklog, score

ROOT = Path('observations')
SEEDS = range(40301, 40331)


def index(x):
    return np.ravel_multi_index(x.T, (8,) * 4)


def normalize(a):
    a = a.reshape(len(ALL), 64).astype('f')
    assert len(np.unique(a, axis=0)) == len(ALL)
    return 2 * a / np.linalg.norm(a, axis=1, keepdims=True)


def views():
    i, j = np.indices((8, 8))
    a, b, c, d = ALL.T[:, :, None, None]
    pixels = (1.0*(i == a) + (j == b) + ((i+j)%8 == c) + ((i-j)%8 == d))
    r = rng(40300, 17)  # first collision-free draw for both orders
    words = np.array(np.unravel_index(r.choice(512, 32, replace=False), (8,)*3)).T
    order = r.random(ALL.shape).argsort(1)

    def text(permutation):
        ids = np.take_along_axis(ALL + 8*np.arange(4), permutation, axis=1)
        chars = words[ids].reshape(len(ALL), 12)
        counts = np.zeros((len(ALL), 64))
        np.add.at(counts, (np.arange(len(ALL))[:, None], 8*chars[:, :-1]+chars[:, 1:]), 1)
        return normalize(counts)

    return dict(banks=features(ALL), pixels=normalize(pixels),
                text=text(order), reordered=text(order[:, ::-1]))


class Sender(Agent):
    def __init__(self, seed, width):
        Policy.__init__(self, [seed, 2], {'W': (width, 32)})
        self.base = .125

    def act(self, observations):
        self.x = observations
        z = (observations @ self.w['W']).reshape(-1, 8)
        p = np.exp(z-z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        a = (p.astype(float).cumsum(1) < self.r.random((len(p), 1))).sum(1).clip(max=7)
        p[np.arange(len(p)), a] -= 1
        self.d = -p.reshape(-1, 32)
        return a.reshape(-1, 4).astype('u1')


def run(seed, view, obs):
    f, x = split(seed)
    t = f[rng(seed, 4).integers(len(f), size=100000)]
    pixels_or_features = obs[view][index(t)]
    sender, listener = Sender(seed, pixels_or_features.shape[1]), Agent(seed, 3)
    log = np.empty((len(t), 13), 'u1')
    for start in range(0, len(t), 32):
        batch = slice(start, start+32)
        m = sender.act(pixels_or_features[batch])
        y = listener.act(m)
        hits = (t[batch] == y).sum(1)
        reward = hits.astype('f') / 4
        sender.learn(reward)
        listener.learn(reward)
        log[batch] = np.column_stack((t[batch], m, y, hits))
    save(ROOT/f'{seed}-{view}.npz', dict(log=log, A=sender.w['W'], B=listener.w['W']))


def evaluate(seed, view, obs):
    f, x = split(seed)
    with np.load(ROOT/f'{seed}-{view}.npz') as ar:
        A, B = ar['A'], ar['B']
        checklog(ar['log'], f[rng(seed, 4).integers(len(f), size=100000)])
    assert np.isfinite(A).all() and np.isfinite(B).all()
    row = dict(seed=seed, view=view)
    tests = [('familiar', view, f), ('held', view, x)]
    if view == 'text':
        tests.append(('reordered', 'reordered', x))
    for name, source, target in tests:
        m = (obs[source][index(target)] @ A).reshape(-1, 4, 8).argmax(2)
        score(row, name, greedy(m, B), target)
        if name == 'held':
            score(row, 'shuffle', greedy(rng(seed, 6).permutation(m), B), target)
    return row


def report(rows):
    summary = {}
    ix = rng(40300, 99).integers(len(SEEDS), size=(20000, len(SEEDS)))
    for view in ('banks', 'pixels', 'text'):
        group = [r for r in rows if r['view'] == view]
        assert [r['seed'] for r in group] == list(SEEDS)
        values = {k: np.array([r[k] for r in group]) for k in group[0]
                  if k not in ('seed', 'view')}
        delta = values['held_exact'] - values['shuffle_exact']
        summary[view] = {k: float(v.mean()) for k, v in values.items()}
        summary[view].update(wins=int((delta > 0).sum()), gain=float(delta.mean()),
                             ci=np.quantile(delta[ix].mean(1), [.025, .975]).tolist())
    return summary


if __name__ == '__main__':
    import sys
    obs = views()
    ROOT.mkdir(exist_ok=True)
    rows = []
    for seed in SEEDS:
        for view in ('banks', 'pixels', 'text'):
            if '--replay' not in sys.argv:
                run(seed, view, obs)
            rows.append(evaluate(seed, view, obs))
    summary = report(rows)
    print(json.dumps(summary, indent=2))
    result = json.dumps(dict(summary=summary, rows=rows), indent=2)+'\n'
    path = Path('inputs.json')
    if path.exists():
        assert path.read_text() == result
    else:
        path.write_text(result)
