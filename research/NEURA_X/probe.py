from learn import *

def panel(s,f,d):
    ids=GROUP[d]
    r=np.random.default_rng([s,100+d])
    t=np.tile(ids,64)
    a=r.permuted(np.tile(ids,(len(t),1)),axis=1)
    # Verify a full panel of new views before using the invariant raster cache.
    b=bank(f)
    for i in ids:
        src,_=scene(ids,f,r,i,True)
        dst,order=scene(ids,f,r,novel=True)
        assert np.array_equal(sensor(src,True),b[i])
        assert np.array_equal(sensor(dst),b[ids[order]])
    return t,a,b

def score(s,f,d,out):
    w=load(s,f)
    t,a,b=panel(s,f,d)
    sender,listener=agents(w,b)
    m=sender.emit(b[t],False)
    assert np.array_equal(m,send(w,b[t],'3'))
    def check(q,options):
        p=listener.select(options,q,False)
        assert np.array_equal(p,receive(w,b,q,options))
        return p
    values={}
    prefix=str(d)+'_'
    out[prefix+'t']=t
    out[prefix+'a']=a
    for k,q in [('intact',m),('shuffle',np.random.default_rng([s,200+d]).permutation(m)),('constant',np.zeros_like(m))]:
        act=check(q,a)
        out[prefix+k]=np.column_stack([q,act])
        values[k]=float(np.mean(a[np.arange(len(t)),act]==t))
    if d==2:
        ids=[i for i in GROUP[2] if WORDS[i][1]!=WORDS[i][2]]
        u=np.tile(ids,64)
        pair=np.array([[i,INDEX[(WORDS[i][0],WORDS[i][2],WORDS[i][1])]] for i in u])
        pair[len(u)//2:]=pair[len(u)//2:,::-1]
        q=sender.emit(b[u],False)
        act=check(q,pair)
        out['pair']=np.column_stack([u,pair,q,act])
        values['attachment']=float(np.mean(pair[np.arange(len(u)),act]==u))
    return values

def pilot():
    rows={}
    for f in FAMILIES:
        diffs=[]
        for s in PILOT:
            audit(s,f)
            out={}
            r=[score(s,f,d,out) for d in (1,2)]
            save(ROOT/f'{s}-{f}-pilot.npz',out)
            rows[f'{s}-{f}']=r
            diffs.append(np.mean([x['intact']-x['shuffle'] for x in r]))
        print(f,diffs,np.mean(diffs))
    record('pilot.json',rows)
    for f in FAMILIES:
        delta=[np.mean([x['intact']-x['shuffle'] for x in rows[f'{s}-{f}']]) for s in PILOT]
        assert np.mean(delta)>=.1 and sum(v>0 for v in delta)>=4
if __name__=='__main__':pilot()
