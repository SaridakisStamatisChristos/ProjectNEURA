"""Rescore by indexing weight rows directly and enumerating the entire channel."""
from pilot import *
import json

def forward(x,w):
    return w[x+[0,8,16,24]].sum(1).reshape(len(x),4,8).argmax(2)
def code(x):return x@[512,64,8,1]
def check(row,root=DATA):
    s=row['seed']
    with np.load(root/f'{s}.npz') as ar:A,B,L=ar['A'],ar['B'],ar['log']
    with np.load(root/f'{s}-test.npz') as ar:d=dict(ar)
    assert len(np.unique(np.vstack([d['f'],d['x']]),axis=0))==4096
    assert not np.isin(code(d['x']),code(L[:,:4])).any()
    assert len(np.unique(code(L[:,:4])))==3072
    for log in (L,d['new_log'],d['control_log']):
        assert np.array_equal(log[:,-1],(log[:,:4]==log[:,8:12]).sum(1))
    dec=forward(ALL,B)
    for k in ['f','x']:
        m=forward(d[k],A)
        y=dec[code(m)]
        assert np.array_equal(m,d['fm' if k=='f' else 'm'])
        assert np.array_equal(y,d['fy' if k=='f' else 'y'])
    x=d['x']
    correct=(y==x).all(1)
    assert correct.mean()==row['held_exact'] and (y==x).mean()==row['held']
    for k in ['new','control']:
        assert (forward(m,d[k+'_w'])==x).mean()==row[k]
    # Two definitions of novelty, including stochastic training traffic.
    novel=~np.isin(code(m),code(d['fm']))
    unseen=~np.isin(code(m),code(L[:,4:8]))
    hits=0
    for j in range(4):
        for v in range(8):
            i,digit=divmod(d['rule'][j,v],8)
            revised=code(m)+(digit-m[:,i])*8**(3-i)
            target=y.copy()
            target[:,j]=v
            hits+=int(((y[:,j]!=v)&(dec[revised]==target).all(1)).sum())
    assert hits/(28*len(x))==row['edit']
    return [int(a.sum()) for a in (correct,novel,novel&correct,unseen,unseen&correct)]

if __name__=='__main__':
    rows=json.loads(Path('results.json').read_text())['rows']
    assert [r['seed'] for r in rows]==list(SEEDS)
    counts=[check(r) for r in rows]
    print(counts,np.sum(counts,0))
