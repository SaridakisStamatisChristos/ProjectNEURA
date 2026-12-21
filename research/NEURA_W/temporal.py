from sequence import *

def time_score(s,test):
    w=load(s,'time')
    t,a=training(s)
    assert w['log'][:,-2].max()<2
    validate_log(w['log'],t,a,3)
    ab=pairs(s,test)
    n=len(ab)
    x=vectors(ab)
    t=np.tile(np.arange(n),2 if test else 64)
    a=np.column_stack([t,(t+n//2)%n])
    a[len(t)//2:]=a[len(t)//2:,::-1]
    sender,listener=agents(w)
    m=sender.emit(x[t],False)
    assert np.array_equal(m,send(w,x[t],'3'))
    sh=np.random.default_rng([s,43]).permutation(m)
    out=dict(t=t,a=a,m=m,shuffle=sh)
    result={}
    pool=np.tile((x[:,:36]+x[:,36:])/2,(1,2))
    assert np.array_equal(pool[a[:,0]],pool[a[:,1]])
    for key,b,q in [('intact',x,m),('shuffled',x,sh),('pooled',pool,m)]:
        listener.bank=b
        p=listener.select(a,q,False)
        assert np.array_equal(p,receive(w,b,q,a))
        result[key]=float(np.mean(a[np.arange(len(t)),p]==t))
        assert result[key]==float(np.mean(p==np.repeat([0,1],len(t)//2)))
        out[key]=p
    assert result['pooled']==.5
    save(root/f'{s}-seq-{int(test)}.npz',out)
    return result

if __name__=='__main__':
    test='--confirm' in sys.argv
    group=confirm if test else pilot
    assert all((root/f'{s}-time.npz').exists() for s in group)
    rows={s:time_score(s,test) for s in group}
    name='time-confirm.json' if test else 'time-pilot.json'
    record(Path(name),rows)
    gain=np.array([r['intact']-r['shuffled'] for r in rows.values()])
    print({k:np.mean([r[k] for r in rows.values()]).item() for k in rows[group.start]},sum(gain>0))
    if not test:assert gain.mean()>=.10 and sum(gain>0)>=4
