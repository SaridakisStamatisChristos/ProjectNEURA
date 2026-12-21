from population import *
from world import record
def load(s,arm):
    with np.load(ROOT/f'{s}-{arm}.npz') as f:return dict(f)

def verify(d,s,arm,n,width=4):
    log=d['log']
    assert log.dtype==np.uint8 and log.shape==(n,9)
    assert log[:,3:8].max()<4 and np.array_equal(log[:,8],log[:,3]==log[:,7])
    rows=log.reshape(-1,BATCH,9)
    assert (rows[:,:,:3]==rows[:,:1,:3]).all()
    plan=list(schedule(s,arm,n,width))
    assert np.array_equal(rows[:,0,:3],[v[:3] for v in plan])
    assert np.array_equal(rows[:,:,3],np.stack([v[3] for v in plan]))
    for side in 'AB':
        pre,post=d['pre'+side],d['post'+side]
        assert np.isfinite(pre).all() and np.isfinite(post).all()
        for j in range(1,len(pre)):
            changed=np.any(pre[j]!=post[j-1],axis=(1,2))
            expected=[i*2+int(side=='B') in replacements(j,arm) if arm in ARMS else False for i in range(len(changed))]
            assert np.array_equal(changed,expected)
    return log

def turnover(s,n):
    result={'seed':s}
    start=2*n//5
    for arm in ARMS:
        d=load(s,arm)
        log=verify(d,s,arm,n)
        if arm=='stable':
            initial=log[:start]
            result['initial']=float(initial[-start//10:,-1].mean())
        else:assert np.array_equal(initial,log[:start])
        early=log[start:].reshape(4,-1,9)[:,:n//20].reshape(-1,9)
        assert np.array_equal(early[:,0],np.repeat(np.arange(1,5),n//20))
        fresh=((2*early[:,1])//3+1==early[:,0])|((2*early[:,2]+1)//3+1==early[:,0])
        if arm=='reset':fresh[:]=True
        result[arm]=float(early[:,-1].mean())
        result[arm+'_new']=float(early[fresh,-1].mean())
        result[arm+'_stages']=early[:,-1].reshape(4,-1).mean(1).tolist()
    result['Y4']=result['stable']-max(result['reset'],result['shuffle'])
    return result

def greedy(A,B,width):
    dots=np.arange(width)
    code=A[:width].reshape(width,3,4).argmax(2)
    y=B[code+[0,4,8]].sum(1).argmax(1)
    check=(np.eye(4,dtype='f')[code].reshape(width,12)@B).argmax(1)
    assert np.array_equal(check,y)
    return (code@[16,4,1]).tolist(),y==dots

def growth(s,other,n):
    d=load(s,'grow')
    stranger=load(other,'grow')
    log=verify(d,s+200,'grow',n)
    result={'late':float(log[-n//10:,-1].mean()),'other':other,'stages':[]}
    for j,width in enumerate([2,3,4]):
        A,B=[d['post'+side][j,0] for side in 'AB']
        code,ok=greedy(A,B,width)
        z=log[log[:,0]==j].reshape(-1,500,9)
        new=z[:,:,3]>=(width-1 if j else 0)
        hits=np.flatnonzero(((z[:,:,-1]*new).sum(1)>=.75*new.sum(1)) & new.any(1))
        row={'code':code,'distinct':len(set(code)),'correct':int(ok.sum()),'acquired':int((hits[0]+1)*500) if len(hits) else None}
        if j:
            row.update(reuse=code[-1] in prev,drift=sum(a!=b for a,b in zip(prev,code)),
                       retained=int((old & ok[:-1]).sum()),loss=float(old.mean()-ok[:-1].mean()))
        prev,old=code,ok
        C=stranger['postB'][j,0]
        row['before']=float(greedy(A,C,width)[1].mean())
        key=18000+10*(s%100)+j+1000*(s>=17300)
        path=ROOT/f'{s}-adapt{j}.npz'
        if not path.exists():save(path,**play(key,'adapt',10000,(A,C),width))
        e=load(s,'adapt'+str(j))
        verify(e,key,'adapt',10000,width)
        assert np.array_equal(e['preA'][0,0],A) and np.array_equal(e['preB'][0,0],C)
        row['after']=float(greedy(e['postA'][0,0],e['postB'][0,0],width)[1].mean())
        result['stages'].append(row)
    return result

if __name__=='__main__':
    if sys.argv[1]=="retry":
        rows=[turnover(s,50000) for s in range(17601,17606)]
        record("retry.json",rows)
        print([r["initial"] for r in rows])
        assert sum(r["initial"]>.35 for r in rows)>=4
        sys.exit()
    pilot=sys.argv[1]=='pilot'
    seeds=list(range(17201,17206) if pilot else range(17301,17331))
    n=50000 if pilot else 200000
    rows=[]
    for s,other in zip(seeds,seeds[1:]+seeds[:1]):
        if len(sys.argv)>2 and s not in map(int,sys.argv[2:]):continue
        row=turnover(s,n)
        row['growth']=growth(s,other,n)
        rows.append(row)
        print(s,row['initial'],row['growth']['late'],row['Y4'],flush=True)
    if len(rows)==len(seeds):
        record('culture_pilot.json' if pilot else 'culture.json',rows)
        if pilot:
            assert sum(r["initial"]>.35 for r in rows)==3 and sum(r['growth']['late']>.35 for r in rows)>=4
