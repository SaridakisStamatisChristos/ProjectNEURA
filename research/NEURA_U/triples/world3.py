import numpy as np,json,hashlib
from pathlib import Path
seeds=range(14501,14506)
root=Path('triples/data')
def split(s):
    r=np.random.default_rng([s,950])
    ax=np.indices((4,4,4)).reshape(3,-1)
    d=sum(r.permutation(4)[x] for x in ax)%4
    parts=np.flatnonzero(d>=2),np.flatnonzero(d<2)
    for ids in parts:
        for i,j in [(0,1),(0,2),(1,2)]:
            assert np.array_equal(np.bincount(4*ax[i,ids]+ax[j,ids]),np.full(16,2))
    return parts

def templates():
    y,x=np.indices((8,8))
    masks=[(x==1)|(y==1)|(x==6)|(y==6),x==y,x+y==7,(x==3)|(y==3)]
    textures=[x%2,y%2,(x+y)%2,(x//2+y//2)%2]
    borders=[(x==0),(x==7),(y==0),(y==7)]
    data=[]
    for a in masks:
        for b in textures:
            for c in borders:
                v=np.where(a|c,2,b)
                v[0,0]=v[7,7]=2
                data.append(v)
    return np.array(data,dtype='u1')
T=templates()
def render(ids,rng):
    n=ids.size
    a=np.zeros((n,12,12),'u1')
    dy,dx=rng.integers(0,5,(2,n,1,1))
    y,x=np.indices((8,8))
    a[np.arange(n)[:,None,None],dy+y,dx+x]=T[ids.ravel()]
    return (a*rng.integers(86,119,(n,1,1))).astype('u1')
def features(a):
    y=a.any(2).argmax(1)
    x=a.any(1).argmax(1)
    b=a[np.arange(len(a))[:,None,None],y[:,None,None]+np.arange(8)[:,None],x[:,None,None]+np.arange(8)]
    p=np.where(b>145,1,np.where(b>0,-1,0)).astype('f')
    return np.column_stack([p.reshape(len(p),64),p.mean(2)])

def seal():
    assert len(np.unique(T,axis=0))==64
    hashes={str(s):hashlib.sha256(np.concatenate(split(s)).astype('u1').tobytes()).hexdigest() for s in seeds}
    p=Path('triples/manifest.json')
    if not p.exists():p.write_text(json.dumps(hashes,indent=2)+'\n')
    assert json.loads(p.read_text())==hashes
    bank=features(render(np.arange(64),np.random.default_rng(815)))
    assert len(np.unique(bank,axis=0))==64
    return bank
if __name__=='__main__':print(len(np.unique(T,axis=0)))
