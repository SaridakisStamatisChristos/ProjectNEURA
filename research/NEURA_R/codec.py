"""One-way synchronous fixed-width channels. All state fitted on train."""
import numpy as np

def pack(d):
    assert d.ndim==2 and d.shape[1] in (2,4,6,8) and d.min()>=0 and d.max()<4
    bits=((d[:,:,None]>>np.array([1,0]))&1).astype('uint8').ravel()
    assert len(bits)%8==0
    return np.packbits(bits)

def unpack(b,k):
    x=np.unpackbits(b).reshape(-1,k,2)
    return 2*x[:,:,0]+x[:,:,1]

def feat(d,mask,wide=False):
    return np.column_stack([np.ones(len(d))]+[
        np.eye(4)[x] if wide or mask>>j&1 else x.astype(float)-1.5
        for j,x in enumerate(d.T)])

def ridge(x,y):
    # Dual when the quadratic readout is wider than its training set.
    n,k=x.shape
    if n<k:return x.T@np.linalg.solve(x@x.T+.1*np.eye(n),y)
    return np.linalg.solve(x.T@x+.1*np.eye(k),x.T@y)

def bank(x,n,seed):
    r=np.random.default_rng([seed,51])
    p=r.normal(size=(8,x.shape[1],2))/np.sqrt(x.shape[1])
    out=[]
    for proj in p:
        z=x@proj
        train=z[:n]
        center=train[r.choice(n,4,replace=False)].copy()
        def assign(v):
            return ((v[:,None,:]-center)**2).sum(2).argmin(1)
        for _ in range(12):
            idx=assign(train)
            for i in range(4):
                if (idx==i).any():center[i]=train[idx==i].mean(0)
        axis=np.linalg.eigh(np.cov(train.T))[1][:,-1]
        if axis[abs(axis).argmax()]<0:axis=-axis
        u=(z-train.mean(0))@axis
        u/=max(u[:n].std(),1e-10)
        out.append((assign(z),np.floor(np.clip(u,-2,2)+2).clip(0,3).astype(int),
                    2*(z[:,0]>=0)+(z[:,1]>=0),u,center,axis))
    return dict(zip(('cat','latent','fixed','float','centers','axes'),[np.stack(v,axis=1) for v in zip(*out)]),projection=p)

def digits(b,k,mask):
    if mask<0:return b['fixed'][:,:k]
    return np.where((mask>>np.arange(k))&1,b['cat'][:,:k],b['latent'][:,:k])

def arms(k):
    return dict(cat=(1<<k)-1,latent=0,hybrid=(1<<(k//2))-1,fixed=-1)

def errors(seed,n):
    r=np.random.default_rng([seed,63])
    u=r.random((n,8))
    burst=(3<<r.integers(0,7,n)).astype('uint8')
    return dict(clean=np.zeros(n,'uint8'),p04=np.packbits(u<.04,axis=1).ravel(),
                p12=np.packbits(u<.12,axis=1).ravel(),burst=burst,erase=burst.copy())

WORDS=np.arange(256)
D=np.array([i.bit_count() for i in range(256)])
def decode(book,erase=0):
    return D[(WORDS[:,None]^book)&(255^erase)].argmin(1)

def channel(p):
    dist=D[WORDS[:,None]^WORDS]
    return p**dist*(1-p)**(8-dist)

def books(seed,payload,x,pred):
    a,b,c,d=(np.arange(16)>>i&1 for i in (3,2,1,0))
    h=np.packbits(np.column_stack([a,b,c,d,a^b^d,a^c^d,b^c^d,a^b^c]),axis=1).ravel()
    r=np.random.default_rng([seed,64])
    candidates=np.stack([r.choice(256,16,replace=False) for _ in range(64)])
    # Aggregate squared distortion by input word and restored payload.
    loss=np.eye(16)[payload].T@(((x[:,None]-pred)**2).mean(2))/len(x)
    ch=channel(.04)
    values=[float((ch[book]*loss[:,decode(book)]).sum()) for book in candidates]
    return dict(repeat=np.arange(16)*17,hamming=h,learned=candidates[np.argmin(values)]),values

def contract():
    checks={}
    for k in (2,4,6,8):
        d=(np.arange(4**k)[:,None]>>np.arange(2*k-2,-1,-2))&3
        packed=pack(d)
        assert np.array_equal(unpack(packed,k),d) and len(packed)*8==2*k*len(d)
        checks[k]=len(d)
    for p in (.04,.12):
        c=channel(p)
        assert np.allclose(c.sum(1),1) and np.isclose(c[0]@D,8*p)
    for a in errors(0,1024).values():assert a.dtype==np.uint8
    return checks
