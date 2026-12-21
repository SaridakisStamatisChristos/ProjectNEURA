import numpy as np,sys,json,hashlib
from pathlib import Path
sys.path.insert(0,'../NEURA_V')
from split import split,commitment

def graph(s):
    rng=np.random.default_rng([s,901])
    a=rng.permutation(8)
    while True:
        b=rng.permutation(8)
        if (b==a).any():continue
        perm=np.argsort(a)[b]
        seen=set()
        i=0
        while i not in seen:
            seen.add(i)
            i=perm[i]
        if len(seen)<8:break
    while True:
        c=rng.permutation(8)
        if ((c!=a)&(c!=b)).all():break
    test=np.sort(np.r_[a+8*np.arange(8),b+8*np.arange(8)])
    dev=c+8*np.arange(8)
    return np.setdiff1d(np.arange(64),np.r_[test,dev]),dev,test

def parts(s,k):
    p=graph(s) if k=='regular' else split(s)
    assert sorted(np.concatenate(p))==list(range(64))
    for ids,n in zip(p,[5,1,2]):
        for a in [ids//8,ids%8]:assert all(np.bincount(a,minlength=8)==n)
    return p

if __name__=='__main__':
    data={f'{s}-{k}':commitment(parts(s,k)) for s in range(14301,14306) for k in ('regular','cyclic')}
    path=Path('v4/manifest.json')
    if not path.exists():path.write_text(json.dumps(data,indent=2)+'\n')
    assert json.loads(path.read_text())==data
