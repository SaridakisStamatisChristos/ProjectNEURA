"""Frozen out-of-process evaluation. No training module or prior scorer imports."""
from scenes import *
import hashlib

def load(s,arm):
    with np.load(ROOT/f'{s}-{arm}.npz') as f:return dict(f)

def audit(log,s,arm,n):
    assert log.dtype==np.uint8 and log.shape==(n,9 if arm=='binary' else 6)
    assert log[:,1:-2].max()<(2 if arm=='binary' else 4)
    if arm=='silent':assert not log[:,1:-2].any()
    assert log[:,-2].max()<64
    pos=[]
    for j,(t,tray) in enumerate(schedule(s,n,arm)):
        part=log[100*j:100*j+100]
        assert np.array_equal(part[:,0],t)
        assert np.array_equal(tray[np.arange(100),part[:,-2]]==t,part[:,-1])
        pos.extend(np.where(tray==t[:,None])[1])
    return int(np.bincount(pos).argmax())

def matrices(d,who):
    return {k[len(who)+1:]:v for k,v in d.items() if k.startswith(who+'_')}

def emit(w,x):
    state=np.tanh(x@w['image'])
    m=[]
    for j in range({64:1,4:3,2:6}[w['out'].shape[1]]):
        digit=(state@w['out']).argmax(1)
        m.append(digit)
        if w['out'].shape[1]!=64:state=np.tanh(w['token'][digit]+state@w['rec'])
    if len(m)==1:return ((digit[:,None]>>[4,2,0])&3).astype('u1')
    return np.stack(m,1).astype('u1')

def listen(w,m,tray,images):
    h=np.zeros((len(m),32),dtype='f')
    for symbol in m.T:h=np.tanh(w['token'][symbol]+h@w['rec'])
    score=h@np.tanh(images@w['image']).T
    return np.take_along_axis(score,tray,axis=1).argmax(1)

def trials(s,items,salt,b):
    t=rng(s,salt).permutation(np.repeat(items,64))
    tray=rng(s,salt+1).random((len(t),64)).argsort(1).astype('u1')
    x=aligned(paint(t,rng(s,salt+2)))
    assert np.array_equal(x,b[t])
    r=rng(s,salt+3)
    for block in np.array_split(tray,len(t)//64):
        assert np.array_equal(aligned(paint(block,r)),b[block.ravel()])
    return t,tray,x,rng(s,salt+4).permutation(len(t))

def number(m):return m@[16,4,1]

def observers(items,bank,log,known,m,tray):
    # Compute against all 64 packets, then index by observed packet.
    codes=np.indices((4,4,4)).reshape(3,-1).T
    hist=np.zeros((64,64),int)
    np.add.at(hist,(number(log[:,1:4]),log[:,0]),1)
    def mode(table):
        ref=table.argmax(1)
        ref[table.sum(1)==0]=hist.sum(0).argmax()
        return ref
    lookup=np.zeros_like(hist)
    np.add.at(lookup,(number(known),items),1)
    answers={'frequency':mode(hist),'lookup':mode(lookup)}
    counts=hist[:,items].T.reshape(-1,4,4,4)
    p=np.ones((len(items),64))
    for j in range(3):
        single=counts.sum(tuple(k for k in (1,2,3) if k!=j+1))+1
        factor=single[:,codes[:,j]]/single.sum(1,keepdims=True)
        p*=factor
        if j==0:q=factor.copy()
        else:
            pair=counts.sum(3 if j==1 else 1)+1
            q*=(pair/pair.sum(2,keepdims=True))[:,codes[:,j-1],codes[:,j]]
    answers.update(unigram=items[p.argmax(0)],bigram=items[q.argmax(0)])
    dist=((bank[:,None]-bank[None,:])**2).sum(2)
    return {k:np.take_along_axis(dist[v[number(m)]],tray,axis=1).argmin(1) for k,v in answers.items()}

def evaluate(s):
    pilot=s in PILOT
    n=50000 if pilot else 200000
    train,dev,held=split(s)
    b=bank()
    d={k:load(s,k) for k in ARMS}
    for arm,w in d.items():
        assert all(np.isfinite(v).all() for v in w.values())
        pos=audit(w['log'],s,arm,n)
        if arm=='3':position=pos
    d['half']={k.replace('_half_','_'):v for k,v in d['3'].items() if '_half_' in k}
    row={'seed':s}
    tape={}
    for label,items,salt in [('f',train,20),('v',held,40)][:1 if pilot else 2]:
        t,tray,x,order=trials(s,items,salt,b)
        tape[label+'_target']=t
        tape[label+'_tray']=tray
        ix=np.arange(len(t))
        def add(key,y):
            assert y.shape==t.shape and y.min()>=0 and y.max()<64
            tape[label+'_y_'+key]=y.astype('u1')
            row[label+'_'+key]=float(np.mean(tray[ix,y]==t))
        for arm,w in d.items():
            R=matrices(w,'receiver')
            m=np.zeros((len(t),3),'u1') if arm=='silent' else emit(matrices(w,'sender'),x)
            tape[label+'_m_'+arm]=m
            add(arm,listen(R,m,tray,b))
            if arm=='silent':continue
            add(arm+'_shuffle',listen(R,m[order],tray,b))
            if arm!='3':continue
            add('delete',listen(R,np.zeros_like(m),tray,b))
            known=emit(matrices(w,'sender'),b[train])
            nearest=((x[:,None]-b[train])**2).sum(2).argmin(1)
            add('near',listen(R,known[nearest],tray,b))
            for k,y in observers(train,b,w['log'],known,m,tray).items():add(k,y)
            add('split',(tray==items[0]).argmax(1))
            add('position',np.full(len(t),position))
            add('random',rng(s,salt+5).integers(64,size=len(t)))
            add('attribute',(tray==np.array([items[items//8==j][0] for j in range(8)])[t//8,None]).argmax(1))
            assert row[label+'_attribute']==8/len(items)
    for k in ('3','flat','binary','skew','half'):
        row['gain_'+k]=row['f_'+k]-max(row['f_silent'],row['f_'+k+'_shuffle'])
    row['U3']=row['gain_3']
    if not pilot:row['V1']=row['v_3']-max(row['v_'+k] for k in ['silent','3_shuffle','flat','near','frequency','attribute'])
    save(ROOT/f'{s}-evaluation.npz',tape)
    record(ROOT/f'{s}-row.json',row)
    print(s,row['U3'],row.get('V1'),flush=True)
    return row

def manifest(seeds):
    return {str(s):[g.tolist() for g in split(s)] for s in seeds}

def lock(seeds):
    hashes={}
    for s in seeds:
        for a in ARMS:
            p=ROOT/f'{s}-{a}.npz'
            hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    record('policies.json',hashes)

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='pilot':
        rows=[evaluate(s) for s in PILOT]
        record('pilots.json',rows)
        assert sum(r['U3']>=.10 for r in rows)>=4
    elif mode=='plan':record('splits.json',manifest([*PILOT,*TEST]))
    else:
        assert json.loads(Path('splits.json').read_text())==manifest([*PILOT,*TEST])
        if mode=='lock':lock(TEST)
        elif mode=='confirm':
            assert Path('policies.json').exists()
            lock(TEST)
            record('results.json',[evaluate(s) for s in TEST])
        else:raise ValueError(mode)
