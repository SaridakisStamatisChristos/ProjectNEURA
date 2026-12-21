"""Private scene renderer. Structural labels stay on the evaluator side."""
from itertools import product
from pathlib import Path
import numpy as np,json,hashlib
PILOT=range(16001,16006)
TEST=range(16101,16131)
FAMILIES=('boxes','links')
ROOT=Path('data')
# Paths start at the object and proceed outwards.
WORDS=[bits for d in range(1,5) for bits in product(range(2),repeat=d+1)]
GROUP={d:np.array([j for j,w in enumerate(WORDS) if len(w)==d+1]) for d in range(1,5)}
INDEX={w:i for i,w in enumerate(WORDS)}
def tile(w,f):
    a=np.zeros((11,11),'u1')
    a[0,0]=64 # orientation fiducial
    if f=='boxes':
        a[5,5]=100+100*w[0]
        for j,b in enumerate(w[1:],1):
            lo,hi=5-j,5+j
            a[[lo,hi],lo:hi+1]=a[lo:hi+1,[lo,hi]]=100+100*b
    else:
        a[5,1]=100+100*w[0]
        for j,b in enumerate(w[1:],1):
            # colored connector to a neutral successor node, arrowheads point right
            x=2*j
            a[4:7,x]=100+100*b
            a[5,x+1]=40
    return a
def render(ids,f,turn=0,dx=0,dy=0):
    a=np.stack([tile(WORDS[i],f) for i in ids])
    z=np.zeros((len(a),15,15),'u1')
    z[:,2+dy:13+dy,2+dx:13+dx]=np.rot90(a,turn,axes=(1,2))
    return z

def pixels(z):
    # Register by fiducial only. Fold the 9x9 raster by summing two edge columns.
    crops=[]
    for im in z:
        y,x=np.argwhere(im==64).item(0),np.argwhere(im==64).item(1)
        k={(False,False):0,(True,False):1,(True,True):2,(False,True):3}[y>7,x>7]
        im=np.rot90(im,-k)
        (y,x),=np.argwhere(im==64)
        crops.append(im[y+1:y+10,x+1:x+10])
    a=np.stack(crops)
    v=((a==200).astype('f')-(a==100).astype('f'))*.5
    v[:,:,0]+=v[:,:,8]
    return v[:,:,:8].reshape(len(z),72).copy()
def bank(f):
    return pixels(render(range(60),f))
def draws(s,n):
    r=np.random.default_rng([s,72])
    for _ in range(n//100):
        d,k=((1,4),(2,4),(2,8))[int(r.integers(3))]
        ids=GROUP[d]
        a=r.permuted(np.tile(ids,(100,1)),axis=1)[:,:k].astype('u1')
        t=a[np.arange(100),r.integers(k,size=100)]
        yield t,a
def seal():
    d={}
    for s in [*PILOT,*TEST]:
        d[str(s)]=hashlib.sha256(np.random.default_rng([s,72]).bytes(64)).hexdigest()
    d['worlds']={f:hashlib.sha256(render(range(60),f).tobytes()).hexdigest() for f in FAMILIES}
    p=Path('manifest.json')
    if not p.exists():p.write_text(json.dumps(d,indent=2)+'\n')
    assert json.loads(p.read_text())==d

def scene(ids,f,r,mark=None,novel=False):
    # Local view ports are traversed in random order. The second plane marks focus.
    order=r.permutation(len(ids))
    images=[]
    for i in np.asarray(ids)[order]:
        dx,dy=r.integers(-2,3,2) if novel else r.integers(-1,2,2)
        turn=int(r.integers(2))+2*int(novel)
        images.append(render([i],f,turn,dx,dy)[0])
    z=np.stack(images)
    focus=np.zeros_like(z)
    if mark is not None:
        focus[np.asarray(ids)[order]==mark,7,7]=255
    return np.stack([z,focus],axis=1),order

def sensor(view,marked=False):
    z,m=view[:,0],view[:,1]
    if marked:
        (j,),=np.argwhere(m.any((1,2)))
        return pixels(z[j:j+1])[0]
    assert not m.any()
    return pixels(z)
