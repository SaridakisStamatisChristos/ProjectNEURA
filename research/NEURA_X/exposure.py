from probe import *
EXTRA=range(16201,16206)
def stream(s,n):
    r=np.random.default_rng([s,72])
    for _ in range(n//100):
        ids=GROUP[int(r.integers(1,5))]
        a=r.permuted(np.tile(ids,(100,1)),axis=1).astype('u1')
        yield a[np.arange(100),r.integers(len(ids),size=100)],a

def run(s,f):
    if not (ROOT/f'{s}-{f}.npz').exists():fit(s,f)
    path=ROOT/f'{s}-{f}-full.npz'
    if not path.exists():
        train.stream=stream
        out=train.train(s,'3',np.resize(bank(f),(64,72)),200000)
        save(path,out)

def evaluate():
    rows={}
    for s in EXTRA:
        for f in FAMILIES:
            for arm,gen in [(f,draws),(f+'-full',stream)]:
                w=load(s,arm)
                log=w['log']
                assert log.shape==(200000,6) and log[:,1:4].max()<4
                for i,(t,a) in enumerate(gen(s,len(log))):
                    z=log[i*100:i*100+100]
                    assert np.array_equal(t,z[:,0]) and z[:,4].max()<a.shape[1]
                    assert np.array_equal((a==t[:,None]).argmax(1)==z[:,4],z[:,5])
                out={}
                row=[]
                for d in GROUP:
                    t,a,b=panel(s,f,d)
                    sender,listener=agents(w,b)
                    m=sender.emit(b[t],False)
                    p=listener.select(a,m,False)
                    assert np.array_equal(m,send(w,b[t],'3'))
                    assert np.array_equal(p,receive(w,b,m,a))
                    out[str(d)]=np.column_stack([t,a,m,p])
                    row.append(float(np.mean(a[np.arange(len(t)),p]==t)))
                rows[f'{s}-{arm}']=row
                save(ROOT/f'{s}-{arm}-check.npz',out)
    record('exposure.json',rows)
    for arm in ['boxes','boxes-full','links','links-full']:
        print(arm,np.mean([rows[f'{s}-{arm}'] for s in EXTRA],axis=0))

if __name__=='__main__':
    if sys.argv[1:]==['score']:evaluate()
    else:
        for s in map(int,sys.argv[1:]):
            assert s in EXTRA
            for f in FAMILIES:run(s,f)
