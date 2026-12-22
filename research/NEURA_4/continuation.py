"""Same-book continuation selection. Run with OPENBLAS_NUM_THREADS=1."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
import numpy as np
from natural import BOOKS, Sender, Policy, features, rng, save, scale

ROOT = Path('continuation_data')
SEEDS = range(40501, 40511)


def prepare(folder):
    parts = [[], []]
    sizes = [[], []]
    for book in BOOKS:
        raw = (folder/f'{book}.txt').read_text()
        body = raw.split('*** START')[1].split('*** END')[0]
        words = re.findall('[A-Za-z]+', body)[1000:-200]
        cut = len(words)*3//4
        for split, pool in enumerate((words[:cut], words[cut:])):
            n = len(pool)//256*4
            sizes[split].append(n)
            parts[split].extend(tuple(w.lower() for w in pool[i:i+32])
                                for i in range(0, n*64, 32))
    assert set(parts[0]).isdisjoint(parts[1])
    freq = Counter(w for row in parts[0] for w in row)
    vocab = {w:i for i,(w,_) in enumerate(freq.most_common(1024))}
    data = dict(sizes=np.array(sizes), vocab=np.array(list(vocab)))
    for split, key in enumerate(('train','test')):
        counts = np.zeros((len(parts[split]), 1024), 'u1')
        for i, row in enumerate(parts[split]):
            for word in row:
                if word in vocab:
                    counts[i, vocab[word]] += 1
        data[key] = counts.reshape(-1, 2, 1024)
    save(ROOT/'counts.npz', data)


def load():
    with np.load(ROOT/'counts.npz') as data:
        train = data['train'].reshape(-1, 1024)
        idf = (1 + np.log((1+len(train))/(1+(train>0).sum(0)))).astype('f')
        sets = []
        for key, sizes in zip(('train','test'), data['sizes']):
            counts = data[key]
            assert len(counts) == sum(sizes) and (sizes%4 == 0).all()
            assert counts.sum(2).min() > 0
            x, y = [scale(counts[:,i]*idf) for i in range(2)]
            sets.append((x, y, sizes))
        return sets


def batches(seed, sizes):
    r = rng(seed, 4)
    # One quartet per book in every batch. Resolve rare duplicate draws.
    q = r.integers(sizes[:,None], size=(1000,8,4))
    while True:
        bad = (np.diff(np.sort(q, axis=2), axis=2)==0).any(2)
        i,j = np.where(bad)
        if not len(i):
            break
        q[i,j] = r.integers(sizes[j,None], size=(len(i),4))
    return q + (sizes.cumsum()-sizes)[:,None]


def train(s, x, y, sizes):
    a = Sender(s, 1024)
    a.base = .25
    b = Policy([s, 3], {'W':(32,1024)})
    logs = []
    for group in batches(s, sizes):
        idx = group.ravel()
        m = a.act(x[idx])
        f = features(m)
        endings = y[group]
        query = (f @ b.w['W']).reshape(8,4,-1)
        scores = query @ endings.transpose(0,2,1)
        choice, grad = b.draw(scores.reshape(32,4))
        reward = (choice == np.arange(32)%4).astype('f')
        dq = (grad.reshape(8,4,4) @ endings).reshape(32,-1)
        b.update({'W': f.T @ (dq*((reward-b.base)/32)[:,None])}, reward, .04)
        a.learn(reward)
        logs.append(np.column_stack((idx,m,choice,reward)).astype('u2'))
    save(ROOT/f'{s}.npz', dict(A=a.w['W'],B=b.w['W'],log=np.vstack(logs)))


def groups(n, book, repeats):
    r = rng(40500, book)
    return np.stack([r.permutation(n).reshape(-1,4) for _ in range(repeats)])


def accuracy(query, y, sizes, repeats):
    out = []
    start = 0
    for book, n in enumerate(sizes):
        sl = slice(start, start+n)
        scores = query[sl] @ y[sl].T
        g = groups(n, book, repeats)
        ranks = scores[g[...,None],g[:,:,None,:]]
        out.append(float((ranks.argmax(-1)==np.arange(4)).mean()))
        start += n
    return out


def evaluate(s, sets):
    with np.load(ROOT/f'{s}.npz') as ar:
        A,B,log = ar['A'],ar['B'],ar['log']
    assert np.isfinite(A).all() and np.isfinite(B).all()
    assert np.array_equal(log[:,0], batches(s, sets[0][2]).ravel())
    assert log[:,1:5].max()<8 and log[:,5].max()<4
    assert np.array_equal(log[:,6], log[:,5]==np.arange(len(log))%4)
    row = dict(seed=s)
    for name,(x,y,sizes),reps in zip(('train','test'), sets, (1,16)):
        m = (x @ A).reshape(-1,4,8).argmax(2)
        values = accuracy(features(m) @ B, y, sizes, reps)
        row[name] = float(np.mean(values))
        if name == 'test':
            row['per_book'] = values
    return row


if __name__ == '__main__':
    ROOT.mkdir(exist_ok=True)
    if '--prepare' in sys.argv:
        prepare(Path(sys.argv[sys.argv.index('--prepare')+1]))
    sets = load()
    print([a[2] for a in sets], flush=True)
    direct = accuracy(*sets[1], 16)
    rows = []
    for s in SEEDS:
        if '--replay' not in sys.argv:
            train(s, *sets[0])
        rows.append(evaluate(s, sets))
        print(s,rows[-1]['train'],rows[-1]['test'],flush=True)
    means = {k:np.mean([r[k] for r in rows], axis=0).tolist() for k in ('train','test','per_book')}
    result = dict(books=BOOKS, sizes=[a[2].tolist() for a in sets], means=means,
                  direct=float(np.mean(direct)), direct_per_book=direct, shuffle=.25, rows=rows)
    print(means, result['direct'])
    path = Path('continuation.json')
    content = json.dumps(result, indent=2)+'\n'
    if path.exists():
        assert path.read_text()==content
    else:
        path.write_text(content)
