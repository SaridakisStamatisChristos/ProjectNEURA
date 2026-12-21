"""One dot per row, a private highlighted row, and a four-button response."""
import numpy as np, json, hashlib
from pathlib import Path
from itertools import product
PILOT=range(17001,17006)
TEST=range(17101,17131)
ARMS=('talk','one','dummy','replay')
ROOT=Path('data')
DOTS=np.array(list(product(range(4),repeat=4)),dtype='u1')
def views(x,q,clear):
    # No target or row identifiers cross the interface. Clear trials reveal a dot.
    eye=np.eye(4,dtype='f')
    dots=eye[x]
    stripe=eye[q]
    visible=(dots*stripe[:,:,None]).sum(1)*clear[:,None]
    return dots.reshape(-1,16),np.column_stack([stripe,visible])

def truth(x,q):
    return x[np.arange(len(x)),q]

def stream(s,n):
    r=np.random.default_rng([s,11])
    x=r.integers(4,size=(n,4),dtype='u1')
    q=r.integers(4,size=n,dtype='u1')
    clear=r.integers(8,size=n,dtype='u1')==0
    return x,q,clear

def grid():
    return np.repeat(DOTS,4,axis=0),np.tile(np.arange(4,dtype='u1'),256)

def save(p,**a):
    if p.exists():
        with np.load(p) as old:
            assert set(old.files)==set(a)
            for k,v in a.items():assert np.array_equal(old[k],v),k
    else:
        tmp=p.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**a)
        tmp.replace(p)

def record(p,d):
    p=Path(p)
    if not p.exists():p.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    assert json.loads(p.read_text())==d

def controls():
    x,q=grid()
    t=truth(x,q)
    a,b=views(x,q,np.zeros(len(q),bool))
    assert np.array_equal(a.reshape(-1,4,4).argmax(2),x)
    assert not b[:,4:].any() and np.array_equal(b[:,:4].argmax(1),q)
    assert (np.bincount(q*4+t)==64).all()
    # Privileged constructive protocols, separate from learning.
    first=x[:,0]
    reply=b[:,:4].argmax(1)
    final=truth(x,reply)
    assert np.array_equal(final,t)
    guess=np.column_stack([x[:,:3],np.zeros(len(x),'u1')])
    assert np.mean(truth(guess,q)==t)==.8125
    book=np.unique(guess,axis=0)
    assert len(book)==64
    misses=np.count_nonzero(DOTS[:,None]!=book,axis=2).min(1)
    assert misses.sum()==256-64
    for visible in [False,True]:
        _,b=views(x,q,np.full(len(t),visible))
        if visible:assert np.array_equal(b[:,4:].argmax(1),t)
    print('PASS 1024 hidden and 1024 clear cases, hidden one-way optimum 832/1024, dialogue 1024/1024')

if __name__=='__main__':controls()
