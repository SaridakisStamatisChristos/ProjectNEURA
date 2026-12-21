import sys
sys.path[:0]=['v4','series','.']
from run import parts,commitment,train,trays,stream_for,arms,Policy,Path,np,json,score
root=Path('confirm/data')
seeds=range(14401,14431)

def seal():
    d={f'{s}-{k}':commitment(parts(s,k)) for s in seeds for k in ('hidden','regular')}
    assert len(set(d.values()))==60
    p=Path('confirm/manifest.json')
    if not p.exists():p.write_text(json.dumps(d,indent=2)+'\n')
    assert json.loads(p.read_text())==d

def worker(pipe,role,key,arm):
    model=Policy(role,key,arm)
    if role=='receiver':model.bank=pipe.recv()
    early={}
    while True:
        obs=pipe.recv()
        if obs is None:
            pipe.send({**model.w,**early})
            pipe.close()
            return
        pipe.send(model.emit(obs) if role=='sender' else model.select(*obs))
        model.learn(pipe.recv())
        if model.step==500:early={'early_'+k:v.copy() for k,v in model.w.items()}

def inputs(s,k):
    tr=parts(s,k)[0]
    t=np.random.default_rng([s,72]).choice(tr,200000)
    rng=np.random.default_rng([s,71])
    a=np.vstack([trays(b,rng) if k=='exposed' else rng.permuted(np.tile(tr.astype('u1'),(len(b),1)),axis=1) for b in np.split(t,4)])
    assert all(np.array_equal(x[:50000],y) for x,y in zip((t,a),stream_for(s,k)))
    assert set(t)==set(tr) and np.all((a==t[:,None]).sum(1)==1)
    assert np.all(np.diff(np.sort(a,axis=1),axis=1)>0)
    assert np.array_equal(np.unique(a),np.arange(64) if k=='exposed' else tr)
    return t,a

def fit(s,k,bank):
    tr=parts(s,k)[0]
    visible=bank.copy()
    t,a=inputs(s,k)
    if k!='exposed':
        visible[np.setdiff1d(np.arange(64),tr)]=bank[tr[0]]
        assert set(map(bytes,visible))==set(map(bytes,bank[tr]))
    train.worker=worker
    train.stream=lambda seed,n:zip(t.reshape(-1,100),a.reshape(-1,100,40))
    data=train.train(s,'3',visible,len(t))
    assert np.array_equal(data['log'][:,-1],score(a,t,data['log'][:,-2]))
    path=root/f'{s}-{k}.npz'
    temp=path.with_suffix('.tmp.npz')
    np.savez_compressed(temp,**data)
    temp.replace(path)

if __name__=='__main__':
    seal()
    if sys.argv[1:] and sys.argv[1]!='seal':
        root.mkdir(exist_ok=True)
        bank=train.check()
        for s in map(int,sys.argv[1:]):
            assert s in seeds
            for k in arms:
                if not (root/f'{s}-{k}.npz').exists():fit(s,k,bank)
