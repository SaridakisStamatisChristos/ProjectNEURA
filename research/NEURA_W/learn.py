from events import *
import sys
sys.path[:0]=['../NEURA_U/v4','../NEURA_U/series','../NEURA_U','../NEURA_U/p02']
import train
from agents import Policy

def worker(pipe,role,key,arm):
    model=Policy(role,key,'3')
    if role=='receiver':model.bank=pipe.recv()
    while True:
        obs=pipe.recv()
        if obs is None:
            pipe.send(model.w)
            pipe.close()
            return
        if role=='sender':choice=model.emit(obs)
        else:
            tray,m=obs
            choice=model.select(tray,np.sort(m,axis=1) if arm=='flat' else m)
        pipe.send(choice)
        model.learn(pipe.recv())

def fit(s,arm):
    ids=split(s)[0]
    t,a=trials(s,ids,50000 if s in PILOT else 200000,'mixed',2)
    ix=np.full(80,-1)
    ix[ids]=np.arange(40)
    assert np.all(ix[a]>=0) and np.all(ix[t]>=0)
    train.worker=worker
    train.stream=lambda seed,n:zip(ix[t].reshape(-1,100),ix[a].reshape(-1,100,4))
    # Existing trainer shuffles 64 local image addresses. Only familiar rows are present.
    B=bank()[np.resize(ids,64)]
    out=train.train(s,'flat' if arm=='bag' else '3',B,len(t))
    log=out['log']
    assert np.array_equal(ids[log[:,0]],t)
    assert np.array_equal(a[np.arange(len(t)),log[:,-2]]==t,log[:,-1])
    path=Path(f'data/{s}-{arm}.npz')
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**out)
    tmp.replace(path)

if __name__=='__main__':
    seal()
    Path('data').mkdir(exist_ok=True)
    for s in map(int,sys.argv[1:]):
        assert s in PILOT or s in CONFIRM
        for arm in (['ordered'] if s in PILOT else ['ordered','bag']):
            if not Path(f'data/{s}-{arm}.npz').exists():fit(s,arm)
