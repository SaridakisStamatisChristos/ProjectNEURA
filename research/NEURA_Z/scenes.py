"""Fresh scene and trial implementation for Series 06."""
import numpy as np
from pathlib import Path
import sys,json
U=Path(__file__).resolve().parent.parent/'NEURA_U'
sys.path[:0]=[str(U),str(U/'series'),str(U/'p02')]
from vision import aligned,reference
PILOT=range(20001,20006)
TEST=range(20101,20131)
ARMS=('3','silent','flat','binary','skew')
ROOT=Path('data')

def rng(seed,k):return np.random.default_rng([seed,k])
def split(seed):
    r=rng(seed,1)
    a,b=r.permutation(8),r.permutation(8)
    gap=(a[:,None]-b[None,:])%8
    groups=[]
    for mask,n in [(gap>=3,5),(gap==2,1),(gap<2,2)]:
        assert (mask.sum(0)==n).all() and (mask.sum(1)==n).all()
        groups.append(np.flatnonzero(mask))
    return groups

def pixel(s,t,i,j):
    u,v=abs(i-3.5),abs(j-3.5)
    inside=(u*u+v*v<=16,u+v<=4,v<2,u<2,u<2 or v<2,
            abs(i-j)<=2,abs(i+j-7)<=2,max(u,v)>2)[s]
    pattern=(j,i,i+j,j>>1,i>>1,(i+j)>>1,(j-i)>>1,(i>>1)+(j>>1))[t]
    return (230 if pattern&1 else 140) if inside else 0

TILES=np.array([[[pixel(k//8,k%8,i,j) for j in range(8)] for i in range(8)] for k in range(64)],'u1')
def paint(ids,r,fixture=None):
    n=ids.size
    if fixture is None:
        top,left,tilt=r.integers(3,size=(3,n,1,1))+np.array([1,1,-1])[:,None,None,None]
        light=r.uniform(.85,1.08,size=(n,1,1)).astype('f')
    else:top,left,tilt,light=fixture
    row=np.arange(8)[None,:,None]
    col=np.arange(8)[None,None,:]+left+np.where(row<4,-tilt,tilt)
    y=np.zeros((n,12,12),'u1')
    y[np.arange(n)[:,None,None],top+row,col]=TILES[ids.ravel()]*light
    return y

def bank():
    return aligned(paint(np.arange(64),rng(0,0)))

def controls():
    import itertools
    b=bank()
    assert len(np.unique(b,axis=0))==64
    for setup in itertools.product(range(1,4),range(1,4),range(-1,2),(.85,1.08)):
        y=paint(np.arange(64),None,setup)
        assert np.array_equal(aligned(y),b) and np.array_equal(reference(y),b)
    targets=np.arange(64)
    code=(targets[:,None]>>[4,2,0])&3
    tray=rng(0,2).permuted(np.tile(targets,(64,1)),axis=1)
    assert np.array_equal(tray[np.arange(64),(tray==(code@[16,4,1])[:,None]).argmax(1)],targets)
    print('PASS 3456 nuisance configurations, 64 unique images and privileged six-bit code')

def schedule(s,n,arm):
    items=split(s)[0]
    if arm=='skew':items=np.repeat(items,np.where(items//8<4,3,1))
    targets=items[rng(s,2).integers(len(items),size=n)]
    orders=rng(s,3)
    for i in range(0,n,100):
        yield targets[i:i+100],orders.random((100,64)).argsort(1).astype('u1')

def record(path,obj):
    p=Path(path)
    if not p.exists():p.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
    assert json.loads(p.read_text())==obj

def save(path,arrays):
    if path.exists():
        with np.load(path) as old:
            assert set(old)==set(arrays)
            for k,v in arrays.items():assert np.array_equal(v,old[k]),k
    else:
        tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**arrays)
        tmp.replace(path)

if __name__=='__main__':controls()
