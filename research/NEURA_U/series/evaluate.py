"""Frozen render verification, all actions and interventions. Run from NEURA_U."""
from train import Policy,ARMS,aligned,reference,render,support
import numpy as np
from pathlib import Path
import sys,json,hashlib
from edits import apply,key,fit
sys.path.insert(0,'../NEURA_V')
from split import split,commitment

def parts(s):
    p=split(s)
    m=json.load(open('../NEURA_V/manifest.json'))[str(s)]
    assert m['sha256']==commitment(p) and list(p[0])==m['train']
    return p

def load(s,arm,root):
    with np.load(root/f'{s}-{arm}.npz') as data:
        roles=[]
        for role in ('sender','receiver'):
            a=Policy(role,77,arm)
            if role!='sender' or arm!='silent':
                for k,v in a.w.items():
                    a.w[k]=data[role+'_'+k]
                    assert a.w[k].shape==v.shape and np.isfinite(a.w[k]).all()
            roles.append(a)
        return (*roles,data['log'])

def lock(s,root):
    train,dev,_=parts(s)
    ids=np.r_[train,dev]
    agent,_,_=load(s,'3',root)
    x=render(ids,np.random.default_rng([s,801]))
    packets=dict(zip(ids,agent.emit(aligned(x),False)))
    rule=fit(train,dev,packets)
    path=root/f'{s}-edit.json'
    data=json.dumps(rule,sort_keys=True)+'\n'
    if not path.exists():path.write_text(data)
    assert path.read_text()==data
    return hashlib.sha256(data.encode()).hexdigest()

def observations(s,salt,ids,bank):
    r=np.random.default_rng([s,salt,1])
    target=np.tile(ids,64)
    tray=r.permuted(np.tile(np.arange(64,dtype='u1'),(len(target),1)),axis=1)
    x=aligned(render(target,np.random.default_rng([s,salt,2])))
    assert np.array_equal(x,bank[target])
    gen=np.random.default_rng([s,salt,3])
    for i in range(0,len(target),128):
        chunk=tray[i:i+128]
        visible=render(chunk,gen)
        assert np.array_equal(aligned(visible),bank[chunk.ravel()])
    return target,tray,x

def evaluate(s,root):
    train,dev,test=parts(s)
    table=json.loads((root/f'{s}-edit.json').read_text())['table']
    bank=reference(render(np.arange(64),np.random.default_rng([s,800])))
    agents={arm:load(s,arm,root) for arm in ARMS}
    out={}
    for phase,salt,ids in [('f',802,train),('fresh',803,train),('v',804,test)]:
        t,tray,x=observations(s,salt,ids,bank)
        rng=np.random.default_rng([s,salt,4])
        n=len(t)
        def save(k,val):out[phase+'_'+k]=val.astype('u1')
        save('target',t)
        save('tray',tray)
        for arm in (ARMS if phase=='f' else (['3'] if phase=='fresh' else ['3','flat','silent'])):
            a,b,_=agents[arm]
            b.bank=bank
            msg=a.emit(x,False) if arm!='silent' else np.zeros((n,3),'u1')
            save(arm+'msg',msg)
            save(arm,b.select(tray,msg,False))
        if phase=='fresh':continue
        agent,listener,log=agents['3']
        m=out[phase+'_3msg']
        def intervene(k,q):
            save(k+'msg',q)
            save(k,listener.select(tray,q,False))
        intervene('shuffle',rng.permutation(m))
        if phase=='f':
            intervene('constant',np.zeros_like(m))
            intervene('random',rng.integers(4,size=m.shape,dtype='u1'))
            continue
        library=agent.emit(bank[train],False)
        nearest=((x[:,None]-bank[train])**2).sum(2).argmin(1)
        intervene('near',library[nearest])
        histogram=np.zeros((64,64),int)
        np.add.at(histogram,(log[:,1:4]@[16,4,1],log[:,0]),1)
        mode=histogram.argmax(1)
        mode[histogram.sum(1)==0]=histogram.sum(0).argmax()
        expected=mode[m@[16,4,1]]
        # Each candidate occurs once. Its zero distance to its exemplar is unique.
        save('frequency',(tray==expected[:,None]).argmax(1))
        for axis in ['x','y']:
            dest={a:next(b for b in test if (key(a,b) or '').startswith(axis)) for a in test}
            goal=np.array([dest[a] for a in t])
            save(axis+'goal',goal)
            edited=np.stack([apply(z,table.get(key(a,b))) for a,b,z in zip(t,goal,m)])
            intervene(axis+'edit',edited)
            shifts=rng.integers(1,4,size=m.shape)
            mask=rng.random(m.shape).argsort(1)<(edited!=m).sum(1)[:,None]
            intervene(axis+'noise',((m+shifts*mask)%4).astype('u1'))
            intervene(axis+'other',library[rng.integers(len(train),size=n)])
    np.savez_compressed(root/f'{s}-eval.npz',**out)

if __name__=='__main__':
    root=Path(sys.argv[1])
    seeds=list(map(int,sys.argv[2:]))
    assert all((root/f'{s}-{arm}.npz').exists() for s in seeds for arm in ARMS)
    locks={s:lock(s,root) for s in seeds}
    p=root/'edits.json'
    if p.exists():assert p.read_text()==json.dumps(locks)
    else:p.write_text(json.dumps(locks))
    for s in seeds:
        evaluate(s,root)
        print(s,'frozen',flush=True)
