from learn import *
from verify import send,receive,validate_log

root=Path('data')

def load(s,arm):
    with np.load(root/f'{s}-{arm}.npz') as ar:return dict(ar)

def audit(s,arm):
    ids=split(s)[0]
    t,a=trials(s,ids,50000 if s in PILOT else 200000,'mixed',2)
    w=load(s,arm)
    assert all(np.isfinite(v).all() for v in w.values())
    log=w['log'].copy()
    assert log[:,0].max()<40 and log[:,-2].max()<4
    log[:,0]=ids[log[:,0]]
    validate_log(log,t,a,3)
    log[0,-1]^=1
    try:validate_log(log,t,a,3)
    except AssertionError:pass
    else:raise ValueError('tamper accepted')
    return hashlib.sha256((root/f'{s}-{arm}.npz').read_bytes()).hexdigest()

def agents(w):
    result=[]
    for role in ['sender','receiver']:
        p=Policy(role,71,'3')
        p.w={k:w[role+'_'+k] for k in p.w}
        result.append(p)
    return result

def fresh(ids,r,skin=0):
    ids=np.asarray(ids).ravel()
    f=r.integers(2,size=len(ids))
    x,y=r.integers(-1,2,2)
    z=render(ids,f,x,y,skin)
    b=pixels(z)
    assert np.array_equal(b,bank()[ids])
    return b

def base(s,arm,t,a,r,skin=0):
    w=load(s,arm)
    sender,listener=agents(w)
    x=fresh(t,r,skin)
    for block in np.array_split(a,10):fresh(block,r,skin)
    listener.bank=bank()
    m=sender.emit(x,False)
    assert np.array_equal(m,send(w,x,'3'))
    def choose(q):
        if arm=='bag':q=np.sort(q,axis=1)
        p=listener.select(a,q,False)
        assert np.array_equal(p,receive(w,listener.bank,q,a))
        return p
    return m,choose

def record(p,d):
    data=json.dumps(d,indent=2,sort_keys=True)+'\n'
    if not p.exists():p.write_text(data)
    assert p.read_text()==data

def save(p,d):
    if p.exists():
        with np.load(p) as ar:
            assert set(ar.files)==set(d)
            for k,v in d.items():assert np.array_equal(ar[k],v)
    else:np.savez_compressed(p,**d)

def familiar(s,out):
    t,a=trials(s,split(s)[0],2560,'mixed',11)
    m,choose=base(s,'ordered',t,a,np.random.default_rng([s,11,1]))
    sh=np.random.default_rng([s,14]).permutation(m)
    out.update(ft=t,fa=a,fm=m,fp=choose(m),fs=choose(sh),fsm=sh)
    return [float(np.mean(a[np.arange(len(t)),out[k]]==t)) for k in ('fp','fs')]

if __name__=='__main__':
    seal()
    rows={}
    for s in PILOT:
        audit(s,'ordered')
        out={}
        rows[s]=familiar(s,out)
        save(root/f'{s}-pilot.npz',out)
    record(Path('pilot.json'),rows)
    x,y=np.array(list(rows.values())).T
    print(rows,x.mean(),y.mean())
    assert np.mean(x-y)>=.10 and sum(x>y)>=4
