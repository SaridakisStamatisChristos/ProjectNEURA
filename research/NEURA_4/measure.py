from pilot import *
import json, hashlib

def score(d,k,y,x):
    d[k]=float((y==x).mean())
    d[k+'_exact']=float((y==x).all(1).mean())

def edits(m,y,w):
    out=[]
    for i in range(4):
        for v in range(8):
            msg=m.copy()
            msg[:,i]=v
            out.append(greedy(msg,w))
    a=np.stack(out,1)
    return a, (a!=y[:,None,:]).sum(2)==1

def fit(m,y,w):
    a,single=edits(m,y,w)
    rule=np.zeros((4,8),int)
    for j in range(4):
        for v in range(8):
            mask=y[:,j]!=v
            rule[j,v]=((a[mask,:,j]==v)&single[mask]).sum(0).argmax()
    return rule

def intervene(m,y,w,x,rule):
    a,single=edits(m,y,w)
    total=np.zeros(4)
    for j in range(4):
        for v in range(8):
            ix=np.flatnonzero(y[:,j]!=v)
            k=rule[j,v]
            target=a[ix,:,j]==v
            success=target&single[ix]
            ok=success[:,k]
            total+=np.array([ok.sum(),success.sum()/32,target[:,k].sum(),
                             (ok&(x[ix]==y[ix]).all(1)).sum()])
    return dict(zip(['edit','random_edit','target_only','joint_edit'],(total/(len(x)*28)).tolist()))

def checklog(log,t):
    assert log.dtype==np.uint8 and log.shape==(len(t),13) and log.max()<8
    assert np.array_equal(log[:,:4],t)
    assert np.array_equal(log[:,-1],4-(t!=log[:,8:12]).sum(1))

def evaluate(s,root=DATA,exact=False):
    f,x=split(s)
    with np.load(root/f'{s}.npz') as ar:A,B,log=ar['A'],ar['B'],ar['log']
    checklog(log,f[rng(s,4).integers(len(f),size=100000)])
    assert np.isfinite(A).all() and np.isfinite(B).all()
    fm=greedy(f,A)
    fy=greedy(fm,B)
    rule=fit(fm,fy,B)
    idx=rng(s,8).integers(len(f),size=10000)
    new,control=Agent(s,7),Agent(s,7)
    before=new.w['W'].copy()
    out=dict(rule=rule,f=f,fm=fm,fy=fy)
    for k,b,table in [('new',new,fm),('control',control,rng(s,9).permutation(fm))]:
        tape=play(f[idx],None,b,table[idx],exact=exact)
        checklog(tape,f[idx])
        assert np.array_equal(tape[:,4:8],table[idx])
        out[k+'_log']=tape
        out[k+'_w']=b.w['W']
    m=greedy(x,A)
    y=greedy(m,B)
    out.update(x=x,m=m,y=y)
    d=dict(seed=s,packets=len(np.unique(fm,axis=0)))
    for k,t,msg,salt in [('familiar',f,fm,5),('held',x,m,6)]:
        score(d,k,greedy(msg,B),t)
        score(d,k+'_shuffle',greedy(rng(s,salt).permutation(msg),B),t)
    d['per_property']=(y==x).mean(0).tolist()
    dist=(x[:,None]!=f[None,:]).sum(2)
    assert (dist.min(1)==1).all()
    score(d,'nearest',fy[dist.argmin(1)],x)
    d.update(intervene(m,y,B,x,rule))
    for k,w in [('before',before),('new',new.w['W']),('control',control.w['W'])]:
        score(d,k,greedy(m,w),x)
    d['gains']=[d[a]-d[b] for a,b in [('familiar','familiar_shuffle'),('held','held_shuffle'),('edit','random_edit'),('new','control')]]
    d['pass']=min(d['gains'])>=.10
    save(root/f'{s}-test.npz',out)
    return d

if __name__=='__main__':
    rows=[evaluate(s) for s in SEEDS]
    means={k:np.mean([r[k] for r in rows],axis=0).tolist() for k in rows[0] if k not in ('seed','pass')}
    result=dict(rows=rows,means=means,passes=sum(r['pass'] for r in rows))
    p=Path('results.json')
    if not p.exists():p.write_text(json.dumps(result,indent=2)+'\n')
    assert result==json.loads(p.read_text())
    print(means)
    for r in rows:print(r['seed'],r['held_exact'],r['gains'],r['pass'])
