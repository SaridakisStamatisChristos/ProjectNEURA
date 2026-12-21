from check import *
from verify import send,receive
from v4.eval import observe

def views(s,ids):
    target=np.tile(ids,64)
    tray=trays(target,np.random.default_rng([s,904]))
    assert np.all((tray==target[:,None]).sum(1)==1)
    assert np.all(np.diff(np.sort(tray,axis=1),axis=1)>0)
    rng=np.random.default_rng([s,905])
    banks={}
    for change in ('base','lighting','texture'):
        r=np.random.default_rng([s,905])
        bank=observe(np.arange(64),r,change)
        assert np.array_equal(observe(target,r,change),bank[target])
        banks[change]=bank
    # Compare independently rendered candidate views against the invariant bank.
    observe(np.arange(64),rng,'base')
    observe(target,rng,'base')
    for block in np.array_split(tray,len(tray)//128):
        assert np.array_equal(train.aligned(train.render(block,rng)),banks['base'][block.ravel()])
    assert np.array_equal(banks['base'],banks['lighting'])
    return target,tray,banks

def decisions(s,w,target,tray,banks):
    sender,receiver=[Policy(name,71,'3') for name in ['sender','receiver']]
    for name,obj in [('sender',sender),('receiver',receiver)]:
        obj.w={k:w[name+'_'+k] for k in obj.w}
    data={}
    for key in ('base','layout','lighting','texture','shuffle','constant'):
        bank=banks.get(key,banks['base'])
        receiver.bank=bank
        a=tray[:,::-1] if key=='layout' else tray
        m=sender.emit(bank[target],False)
        assert np.array_equal(m,send(w,bank[target],'3'))
        if key=='shuffle':m=np.random.default_rng([s,909]).permutation(m)
        if key=='constant':m=np.zeros_like(m)
        p=receiver.select(a,m,False)
        assert np.array_equal(p,receive(w,bank,m,a))
        data[key]=np.column_stack([m,p]).astype('u1')
    return data

def evaluate(s):
    out={}
    for kind in ('hidden','regular'):
        tr,dev,test=parts(s,kind)
        for phase,ids in [('f',tr),('v',test)]:
            t,a,banks=views(s,ids)
            out[kind+'_'+phase+'_target']=t
            out[kind+'_'+phase+'_tray']=a
            for k in (['hidden','exposed'] if kind=='hidden' else ['regular']):
                model=load(s,k)
                for stage in (50,200):
                    for key,v in decisions(s,weights(model,stage),t,a,banks).items():
                        out[f'{k}_{stage}_{phase}_{key}']=v
    p=root/f'{s}-eval.npz'
    if p.exists():
        with np.load(p) as ar:
            assert set(ar.files)==set(out)
            for k,v in out.items():assert np.array_equal(ar[k],v)
    else:np.savez_compressed(p,**out)
    print(s,'verified',flush=True)

if __name__=='__main__':
    seal()
    hashes=json.loads((root/'models.json').read_text())
    assert len(hashes)==90
    for s in map(int,sys.argv[1:]):
        assert s in seeds
        for k in arms:
            path=root/f'{s}-{k}.npz'
            assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[path.name]
        evaluate(s)
