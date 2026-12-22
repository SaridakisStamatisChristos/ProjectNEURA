"""Audit the split and recompute decisions with a literal recurrence."""
import json
from pathlib import Path
import numpy as np
from reversal import ROOT,SEEDS,split


def state(ids,w,rate):
    h = np.zeros((len(ids),32))
    for word in ids.T:
        h *= np.exp(-np.exp(rate.astype(float)))
        h += w[word]
    return h


def verify():
    rows = json.loads(Path('reversal.json').read_text())['fresh']['rows']
    with np.load(ROOT/'inputs.npz') as data:
        pairs = data['pairs']
        x = data['active'][:,-5:]
        passive = data['passive'][:,-7:]
    assert np.array_equal(x[::2],x[1::2][:,[0,4,2,3,1]])
    assert np.array_equal(passive[:,[6,3,1]],x[:,[1,2,4]])
    for s,row in zip(SEEDS,rows,strict=True):
        train,test = split(s,pairs)
        assert len(train)==440 and len(test)==160
        assert set(map(tuple,pairs[train,:2])).isdisjoint(map(tuple,pairs[test,:2]))
        assert (np.bincount(pairs[test,:2].ravel())==20).all()
        with np.load(ROOT/f'{s}.npz') as ar:
            assert np.isin(ar['log'][:,0]//2,train).all()
            y = state(x[:,::-1],ar['B'].T,ar['rb']).reshape(-1,2,32)
            for name,ids in [('active',x),('passive',passive),('last_only',x),('first_only',x)]:
                w = ar['A'].copy()
                if name.endswith('_only'):
                    ids = ids.copy()
                    ids[:,1 if name=='last_only' else 4] = 1023
                    w[1023] = 0
                packet = state(ids,w,ar['ra']).reshape(-1,2,4,8).argmax(3)
                margin = y[:,0]-y[:,1]
                score = sum(margin[np.arange(len(y))[:,None],8*j+packet[:,:,j]] for j in range(4))
                hits = (1+np.sign(score[test])*[1,-1])/2
                assert hits.mean()==row[name],(s,name,hits.mean(),row[name])
                if name=='active':
                    assert (hits==1).all(1).mean()==row['both']
    print('Verified splits and fresh agent decisions')


if __name__=='__main__':
    verify()
