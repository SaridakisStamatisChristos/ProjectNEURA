"""Fit observer-only packet edits and score all eligible donor combinations."""
from probe import *
from itertools import combinations
MASKS=list(combinations(range(3),1))+list(combinations(range(3),2))

def pairs(d):
    return np.array([(i,j,INDEX[WORDS[j][:2]+WORDS[i][2:]]) for i in GROUP[d] for j in GROUP[d]
                     if WORDS[i][:2]!=WORDS[j][:2] and WORDS[i][2:]!=WORDS[j][2:]]).T

def replace(m,q,mask):
    z=m.copy()
    z[:,mask]=q[:,mask]
    return z

def fit(s,f):
    w=load(s,f)
    b=bank(f)
    i,j,k=pairs(2)
    sender,_=agents(w,b)
    # Strictly restrict sender calls to shallow images.
    x,y,z=[sender.emit(b[ids],False) for ids in (i,j,k)]
    hits=[int(np.all(replace(x,y,mask)==z,axis=1).sum()) for mask in MASKS]
    # Alternative loop uses independent inference on depth two only.
    lookup=dict(zip(GROUP[2],send(w,b[GROUP[2]],'3')))
    for mask,n in zip(MASKS,hits):
        assert n==sum(all(lookup[v if l in mask else u][l]==lookup[g][l] for l in range(3)) for u,v,g in zip(i,j,k))
    return dict(mask=list(MASKS[hits.index(max(hits))]),hits=hits)

def lock():
    seal()
    d={}
    for s in TEST:
        for f in FAMILIES:
            h=audit(s,f)
            d[f'{s}-{f}']=dict(sha256=h,**fit(s,f))
    record('locks.json',d)
    print('PASS 60 models, 12000000 training decisions, all shallow masks locked')

def exchange(s,f,d,mask,out):
    w=load(s,f)
    b=bank(f)
    i,j,k=pairs(d)
    m=send(w,b,'3')
    x,y=m[i],m[j]
    ed=replace(x,y,mask)
    r=np.random.default_rng([s,300+d])
    h=(ed!=x).sum(1)
    bits=r.random(x.shape).argsort(1)<h[:,None]
    random=((x+r.integers(1,4,x.shape)*bits)%4).astype('u1')
    a=r.permuted(np.tile(GROUP[d],(len(i),1)),axis=1)
    _,listener=agents(w,b)
    prefix=f'{d}_edit_'
    out[prefix+'cases']=np.column_stack([i,j,k])
    out[prefix+'tray']=a
    choices={}
    for name,q in [('original',x),('copy',ed),('random',random),('donor',y)]:
        p=listener.select(a,q,False)
        assert np.array_equal(p,receive(w,b,q,a))
        out[prefix+name]=np.column_stack([q,p])
        choices[name]=a[np.arange(len(i)),p]
    ok=choices['original']==i
    def joint(name,q):
        return float(np.mean(ok&(q!=x).any(1)&(choices[name]==k)))
    chosen=choices['copy']
    matches=(ed[:,None,:]==m[GROUP[d]][None,:,:]).all(2).sum(1)
    return dict(joint=joint('copy',ed),random=joint('random',random),donor=joint('donor',y),
                preserved=float(np.mean([WORDS[u][2:]==WORDS[v][2:] for u,v in zip(i,chosen)])),
                replaced=float(np.mean([WORDS[u][:2]==WORDS[v][:2] for u,v in zip(j,chosen)])),
                changed=float(np.mean(h>0)),absent=float(np.mean(matches==0)),ambiguous=float(np.mean(matches>1)))

def assess(s):
    locks=json.load(open('locks.json'))
    assert len(locks)==60 and s in TEST
    for f in FAMILIES:
        rule=locks[f'{s}-{f}']
        assert hashlib.sha256((ROOT/f'{s}-{f}.npz').read_bytes()).hexdigest()==rule['sha256']
        out={}
        row={}
        for d in range(1,5):
            item=score(s,f,d,out)
            if d>=3:item.update(exchange(s,f,d,rule['mask'],out))
            row[str(d)]=item
        save(ROOT/f'{s}-{f}-eval.npz',out)
        record(ROOT/f'{s}-{f}.json',row)
    print(s,'verified',flush=True)

if __name__=='__main__':
    if sys.argv[1:] == ['lock']:lock()
    else:
        for s in map(int,sys.argv[1:]):assess(s)
