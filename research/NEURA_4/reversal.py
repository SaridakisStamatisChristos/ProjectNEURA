"""Balanced two-choice role reversals with the v4 recurrent agents."""
import json
from itertools import combinations, product
from pathlib import Path
import sys
import numpy as np
from sequence import Memory, features, rng, save, load

ROOT = Path('reversal_data')
NOUNS = 'dog cat man woman boy girl father mother sister brother doctor captain friend child king queen'.split()
VERBS = 'followed watched asked called chased'.split()
SEEDS = range(40601,40611)


def corpus(vocab, verbs, idf):
    index = {w:i for i,w in enumerate(vocab)}
    pairs = np.array([(a,b,k) for (a,b),k in product(combinations(range(16),2), range(len(verbs)))])
    rows = []
    for i,j,k in pairs:
        for a,b in [(i,j),(j,i)]:
            x,y,v = NOUNS[a],NOUNS[b],verbs[k]
            rows.append((f'the {x} {v} the {y}', f'the {y} was {v} by the {x}'))
    def encode(strings):
        ids = np.full((len(rows),32),1024,dtype='i')
        for i,s in enumerate(strings):
            words = s.split()
            ids[i,-len(words):] = [index[w] for w in words]
        counts = np.zeros((len(rows),1025),'f')
        np.add.at(counts,(np.arange(len(rows))[:,None],ids),1)
        return ids, 2*idf[ids]/np.linalg.norm(counts*idf,axis=1,keepdims=True)
    active, passive = zip(*rows)
    views = dict(active=encode(active), passive=encode(passive),
                 counts=encode([' '.join(sorted(s.split())) for s in active]),
                 listener=encode([' '.join(s.split()[::-1]) for s in active]))
    for name,col in [('first_only',-1),('last_only',-4)]:
        ids,w = views['active']
        masked = w.copy()
        masked[:,col] = 0
        views[name] = ids,masked
    return pairs,views


def split(seed,pairs):
    pos = rng(seed,1).permutation(16)
    d = abs(pos[pairs[:,0]]-pos[pairs[:,1]])
    held = np.minimum(d,16-d)<=2
    return np.flatnonzero(~held),np.flatnonzero(held)


def train(seed,train_ids,views):
    a,b = Memory(seed,2),Memory(seed,3)
    log = []
    for group in rng(seed,4).choice(train_ids,size=(1000,16)):
        idx = (group[:,None]*2+np.arange(2)).ravel()
        z = a.read(views['active'],idx).reshape(-1,8)
        p = np.exp(z-z.max(1,keepdims=True))
        p /= p.sum(1,keepdims=True)
        m = (p.astype(float).cumsum(1)<a.r.random((len(p),1))).sum(1).clip(max=7)
        p[np.arange(len(m)),m] -= 1
        m = m.reshape(-1,4)
        f = features(m).reshape(16,2,32)
        y = b.read(views['listener'],idx).reshape(16,2,32)
        z = (f @ y.transpose(0,2,1)).reshape(32,2)
        q = np.exp(z-z.max(1,keepdims=True))
        q /= q.sum(1,keepdims=True)
        choice = (b.r.random(32)>=q[:,0]).astype(int)
        reward = (choice==np.arange(32)%2).astype('f')
        q[np.arange(32),choice] -= 1
        adv = (reward[:,None]-a.base)/32
        a.learn(-p.reshape(32,32)*adv,reward)
        dy = (-q*adv).reshape(16,2,2).transpose(0,2,1) @ f
        b.learn(dy.reshape(32,32),reward)
        log.append(np.column_stack((idx,m,choice,reward)).astype('u2'))
    save(ROOT/f'{seed}.npz',dict(A=a.w['W'],B=b.w['W'],ra=a.w['rate'],
                                  rb=b.w['rate'],log=np.vstack(log)))


def evaluate(path,seed,views,held,train_ids=None):
    a,b = Memory(seed,2),Memory(seed,3)
    with np.load(path) as ar:
        for agent,w,r in [(a,'A','ra'),(b,'B','rb')]:
            agent.w.update(W=ar[w],rate=ar[r])
            assert np.isfinite(ar[w]).all() and np.isfinite(ar[r]).all()
        if train_ids is not None:
            log = ar['log']
            assert np.array_equal(log[::2,0],2*rng(seed,4).choice(train_ids,size=16000))
            assert np.array_equal(log[1::2,0],log[::2,0]+1)
            assert np.array_equal(log[:,6],log[:,5]==np.arange(len(log))%2)
    y = b.read(views['listener'],slice(None)).reshape(-1,2,32)
    row = dict(seed=seed)
    for name,x in views.items():
        if name=='listener':
            continue
        m = a.read(x,slice(None)).reshape(-1,4,8).argmax(2)
        scores = features(m).reshape(-1,2,32) @ y.transpose(0,2,1)
        target = np.arange(2)
        correct = (scores.argmax(2)==target).astype(float)
        correct += scores[:,:,::-1].argmax(2)==1-target
        correct /= 2
        row[name] = float(correct[held].mean())
        if name=='active':
            row['both'] = float((correct[held]==1).all(1).mean())
            row['exchange'] = float((1-correct[held]).mean())
            row['shuffle'] = (row['active']+row['exchange'])/2
            if train_ids is not None:
                row['train'] = float(correct[train_ids].mean())
    assert row['counts']==row['shuffle']==.5
    return row


def main():
    ROOT.mkdir(exist_ok=True)
    with np.load('continuation_data/counts.npz') as data:
        vocab = data['vocab'].tolist()
    assert 'chased' not in vocab
    pairs,views = corpus(vocab,VERBS[:-1],load()[1])
    frozen = [evaluate(Path(f'sequence_data/{s}-ordered.npz'),s,views,np.arange(len(pairs)))
              for s in range(40501,40511)]
    words = NOUNS+VERBS+['the','was','by']
    pairs,views = corpus(words,VERBS,np.r_[np.ones(1024,'f'),np.float32(0)])
    save(ROOT/'inputs.npz',dict(words=np.array(words),pairs=pairs,active=views['active'][0],
                                  passive=views['passive'][0]))
    rows = []
    for s in SEEDS:
        train_ids,held = split(s,pairs)
        if '--replay' not in sys.argv:
            train(s,train_ids,views)
        row = evaluate(ROOT/f'{s}.npz',s,views,held,train_ids)
        print(row,flush=True)
        rows.append(row)
    result = {}
    for key,group in [('frozen',frozen),('fresh',rows)]:
        means = {k:float(np.mean([r[k] for r in group])) for k in group[0] if k!='seed'}
        result[key] = dict(means=means,rows=group)
        print(key,means)
    path = Path('reversal.json')
    content = json.dumps(result,indent=2)+'\n'
    if path.exists():
        assert path.read_text()==content
    else:
        path.write_text(content)


if __name__=='__main__':
    main()
