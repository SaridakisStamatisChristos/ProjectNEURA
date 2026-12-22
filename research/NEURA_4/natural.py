"""Natural English source identification. See NATURAL.md."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
import numpy as np
from inputs import Sender
from pilot import Policy, features, rng, save

BOOKS = [11, 35, 74, 120, 345, 1342, 1400, 1661]
ROOT = Path('natural_data')
SEEDS = range(40401, 40411)


def prepare(folder):
    train, test = [], []
    for book in BOOKS:
        raw = (folder/f'{book}.txt').read_text()
        body = raw.split('*** START')[1].split('*** END')[0]
        words = re.findall('[A-Za-z]+', body)[1000:-200]
        cut = len(words)*3//4
        for pool, count, dest in [(words[:cut], 240, train), (words[cut:], 80, test)]:
            starts = np.linspace(0, len(pool)-64, count, dtype=int)
            assert np.diff(starts).min() >= 64
            dest.extend(pool[i:i+64] for i in starts)
    assert len(set(map(tuple, train+test))) == 2560
    freq = Counter(w.lower() for row in train for w in row)
    vocab = {w:i for i,(w,_) in enumerate(freq.most_common(512))}

    def encode(rows, mask=False):
        counts = np.zeros((len(rows), 512), 'u1')
        for i, row in enumerate(rows):
            for w in row:
                if w.lower() in vocab and (not mask or w.islower()):
                    counts[i, vocab[w.lower()]] += 1
        return counts

    save(ROOT/'counts.npz', dict(train=encode(train), test=encode(test),
                                 masked=encode(test, True), vocab=np.array(list(vocab))))


def scale(x):
    return 2*x.astype('f') / np.maximum(1, np.linalg.norm(x.astype('f'), axis=1, keepdims=True))


class Listener(Sender):
    def __init__(self, seed):
        Policy.__init__(self, [seed, 3], {'W': (32, 8)})
        self.base = .125

    def act(self, packet):
        self.x = features(packet)
        z = self.x @ self.w['W']
        p = np.exp(z-z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        a = (p.astype(float).cumsum(1) < self.r.random((len(p), 1))).sum(1).clip(max=7)
        p[np.arange(len(p)), a] -= 1
        self.d = -p
        return a


def trials(s):
    return rng(s, 4).integers(1920, size=(1000, 32))


def train(s, x):
    a, b = Sender(s, 512), Listener(s)
    log = []
    for idx in trials(s):
        m = a.act(x[idx])
        y = b.act(m)
        reward = (y == idx//240).astype('f')
        a.learn(reward)
        b.learn(reward)
        log.append(np.column_stack((idx, m, y, reward)).astype('u2'))
    save(ROOT/f'{s}.npz', dict(A=a.w['W'], B=b.w['W'], log=np.vstack(log)))


def evaluate(s, views):
    with np.load(ROOT/f'{s}.npz') as ar:
        A, B, log = ar['A'], ar['B'], ar['log']
    assert np.isfinite(A).all() and np.isfinite(B).all()
    assert np.array_equal(log[:, 0], trials(s).ravel())
    assert log[:, 1:6].max() < 8
    assert np.array_equal(log[:, 6], log[:, 5] == log[:, 0]//240)
    row = dict(seed=s)
    for name, x in views.items():
        labels = np.repeat(np.arange(8), len(x)//8)
        m = (x @ A).reshape(-1, 4, 8).argmax(2)
        y = (features(m) @ B).argmax(1)
        row[name] = float((y == labels).mean())
        if name == 'test':
            row['per_book'] = (y == labels).reshape(8, 80).mean(1).tolist()
            row['shuffle'] = float(((features(rng(s, 6).permutation(m)) @ B).argmax(1) == labels).mean())
    return row


if __name__ == '__main__':
    ROOT.mkdir(exist_ok=True)
    if '--prepare' in sys.argv:
        prepare(Path(sys.argv[sys.argv.index('--prepare')+1]))
    with np.load(ROOT/'counts.npz') as data:
        views = {k:scale(data[k]) for k in ('train','test','masked')}
        counts = data['train'].reshape(8, 240, 512).sum(1)+1.
        weights = np.log(counts/counts.sum(1, keepdims=True))
        direct = {k:float(((data[k] @ weights.T).argmax(1) == np.repeat(np.arange(8), 80)).mean())
                  for k in ('test','masked')}
    rows = []
    for s in SEEDS:
        if '--replay' not in sys.argv:
            train(s, views['train'])
        rows.append(evaluate(s, views))
        print(rows[-1], flush=True)
    means = {k:np.mean([r[k] for r in rows], axis=0).tolist() for k in rows[0] if k!='seed'}
    print(means, direct)
    result = json.dumps(dict(books=BOOKS, means=means, direct=direct, rows=rows), indent=2)+'\n'
    path = Path('natural.json')
    if path.exists():
        assert path.read_text() == result
    else:
        path.write_text(result)
