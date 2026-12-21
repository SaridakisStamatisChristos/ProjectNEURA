from scenes import *
import sys
sys.path[:0]=['../NEURA_U/v4','../NEURA_U/series','../NEURA_U','../NEURA_U/p02']
import train
from agents import Policy
from verify import send,receive

def fit(s,f):
    n=50000 if s in PILOT else 200000
    # Invariant cache, equivalent to sampling a view for each encounter.
    r=np.random.default_rng([s,88])
    src,_=scene(np.arange(12),f,r,0)
    dst,order=scene(np.arange(12),f,r)
    cache=sensor(dst)[np.argsort(order)]
    assert np.array_equal(sensor(src,True),cache[0])
    assert np.array_equal(cache,bank(f)[:12])
    train.stream=draws
    data=train.train(s,'3',np.resize(cache,(64,72)),n)
    dest=ROOT/f'{s}-{f}.npz'
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**data)
    tmp.replace(dest)

def load(s,f):
    with np.load(ROOT/f'{s}-{f}.npz') as ar:return dict(ar)

def verify_log(log,s,n):
    assert log.dtype==np.uint8 and log.shape==(n,6) and log[:,1:4].max()<4
    for i,(t,a) in enumerate(draws(s,n)):
        z=log[i*100:i*100+100]
        assert np.array_equal(t,z[:,0]) and z[:,-2].max()<a.shape[1]
        assert (a<12).all() and np.all((a==t[:,None]).sum(1)==1)
        assert np.array_equal((a==t[:,None]).argmax(1)==z[:,-2],z[:,-1])

def audit(s,f):
    w=load(s,f)
    assert all(np.isfinite(v).all() for v in w.values())
    verify_log(w['log'],s,50000 if s in PILOT else 200000)
    bad=w['log'][:100].copy()
    bad[0,-1]^=1
    try:verify_log(bad,s,100)
    except AssertionError:pass
    else:raise ValueError('tamper accepted')
    return hashlib.sha256((ROOT/f'{s}-{f}.npz').read_bytes()).hexdigest()

def agents(w,b):
    roles=[]
    for role in ['sender','receiver']:
        p=Policy(role,71,'3')
        p.w={k:w[role+'_'+k] for k in p.w}
        p.bank=b
        roles.append(p)
    return roles

def record(p,d):
    p=Path(p)
    if not p.exists():p.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    assert json.loads(p.read_text())==d

def save(p,d):
    if p.exists():
        with np.load(p) as ar:
            assert set(ar.files)==set(d)
            for k,v in d.items():assert np.array_equal(ar[k],v),k
    else:np.savez_compressed(p,**d)

if __name__=='__main__':
    seal()
    ROOT.mkdir(exist_ok=True)
    for s in map(int,sys.argv[1:]):
        assert s in PILOT or s in TEST
        for f in FAMILIES:
            if not (ROOT/f'{s}-{f}.npz').exists():fit(s,f)
