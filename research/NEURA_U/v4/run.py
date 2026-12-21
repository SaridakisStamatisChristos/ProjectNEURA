from parts import *
sys.path[1:1]=['series','.']
import train
from v4.agents import Policy,worker
train.worker=worker
from world import score,render

arms=('exposed','hidden','regular')
def trays(t,r):
    order=r.permuted(np.tile(np.arange(64,dtype='u1'),(len(t),1)),axis=1)
    other=order[order!=t[:,None]].reshape(len(t),63)[:,:39]
    return r.permuted(np.column_stack([other,t]).astype('u1'),axis=1)

def stream_for(s,k):
    tr=parts(s,k)[0]
    t=np.random.default_rng([s,72]).choice(tr,50000)
    rng=np.random.default_rng([s,71])
    a=trays(t,rng) if k=='exposed' else rng.permuted(np.tile(tr.astype('u1'),(len(t),1)),axis=1)
    return t,a

def run(s,k,bank):
    tr=parts(s,k)[0]
    t,a=stream_for(s,k)
    def stream(seed,n):
        assert seed==s and n==50000
        for i in range(0,n,100):yield t[i:i+100],a[i:i+100]
    train.stream=stream
    # Substitute only familiar rows in all unused addresses before spawning.
    visible=bank.copy()
    if k!='exposed':
        visible[np.setdiff1d(np.arange(64),tr)]=bank[tr[0]]
        assert np.array_equal(visible[a],bank[a])
        assert set(a.ravel())==set(tr) and len(np.unique(visible,axis=0))==40
    out=train.train(s,'3',visible,50000)
    assert np.array_equal(out['log'][:,-1],score(a,t,out['log'][:,-2]))
    np.savez_compressed(f'v4/data/{s}-{k}.npz',**out)

if __name__=='__main__':
    bank=train.check()
    for s in map(int,sys.argv[1:]):
        assert 14301<=s<=14305
        for k in arms:
            assert commitment(parts(s,k))==json.load(open('v4/manifest.json'))[f"{s}-"+('regular' if k=='regular' else 'cyclic')]
            assert not Path(f'v4/data/{s}-{k}.npz').exists()
            run(s,k,bank)
