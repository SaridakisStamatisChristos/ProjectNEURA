import sys,json,time,multiprocessing as mp
from pathlib import Path
import numpy as np
sys.path[:0]=['.','p02']
from agents import worker,Policy
import policy
from vision import aligned,reference
from world import T,score,render

ARMS=['3','silent','flat','1','2','4']
def support(seed):
    path='../NEURA_V/manifest.json' if seed<14200 else 'p02/manifest.json'
    return np.array(json.loads(Path(path).read_text())[str(seed)]['train'])

def check():
    if not __debug__:raise RuntimeError('Assertions required')
    bank=aligned(render(np.arange(64),np.random.default_rng(59)))
    assert np.unique(bank,axis=0).shape[0]==64
    for dy in (1,2,3):
        for dx in (1,2,3):
            for tilt in (-1,0,1):
                for light in (.85,1.08):
                    x=np.zeros((64,12,12),'u1')
                    for j in range(8):
                        k=dx+tilt*(1 if j>=4 else -1)
                        x[:,dy+j,k:k+8]=T[:,j]*light
                    assert np.array_equal(aligned(x),bank) and np.array_equal(reference(x),bank)
    # The low band lies in [119,151], the high band in [195,248].
    rng=np.random.default_rng(7)
    tray=rng.permuted(np.tile(np.arange(64),(100,1)),axis=1)
    msg=rng.integers(4,size=(100,3),dtype='u1')
    reward=rng.integers(2,size=100).astype('f')
    policy.features=aligned
    for role in ['sender','receiver']:
        p=Policy(role,111,'3')
        q=policy.Agent(role,111)
        if role=='sender':
            x=render(rng.integers(64,size=100),rng)
            assert np.array_equal(p.emit(aligned(x)),q.act(dict(image=x),True))
        else:
            p.bank=bank
            assert np.array_equal(p.select(tray,msg),q.act(dict(tray=render(tray,rng),wire=msg),True))
        for k,g in p.gradient(reward).items():
            np.testing.assert_allclose(g,q.gradient(reward)[k],atol=2e-6,rtol=1e-4)
    print('PASS 3456 renders and local policy gradients',flush=True)
    return bank

def read(c):
    if not c.poll(45):raise TimeoutError
    return c.recv()

def stream(seed,n):
    r=np.random.default_rng([seed,71])
    targets=np.random.default_rng([seed,72]).choice(support(seed),n)
    for i in range(0,n,100):
        yield targets[i:i+100],r.permuted(np.tile(np.arange(64,dtype='u1'),(100,1)),axis=1)

def train(seed,arm,bank,n):
    start=time.monotonic()
    ctx=mp.get_context('spawn')
    workers={}
    logs=[]
    try:
        for i,role in enumerate(['sender','receiver']):
            if arm=='silent' and not i:continue
            a,b=ctx.Pipe()
            key=np.random.SeedSequence([seed,91+i]).generate_state(4)
            p=ctx.Process(target=worker,args=(b,role,key,arm))
            p.start()
            b.close()
            workers[role]=(a,p)
        rec=workers['receiver'][0]
        address=np.random.default_rng([seed,73]).permutation(64)
        rec.send(bank[address])
        inverse=np.argsort(address).astype('u1')
        width=3 if arm in ('silent','flat') else int(arm)
        for t,tray in stream(seed,n):
            if arm=='silent':msg=np.zeros((100,3),'u1')
            else:
                send=workers['sender'][0]
                send.send(bank[t])
                msg=read(send)
            assert msg.shape==(100,width) and msg.dtype==np.uint8 and msg.max()<4
            rec.send((inverse[tray],msg))
            act=read(rec)
            reward=score(tray,t,act)
            for c,_ in workers.values():c.send(reward)
            logs.append(np.column_stack([t,msg,act,reward]).astype('u1'))
        out={'log':np.vstack(logs)}
        for role,(c,p) in workers.items():
            c.send(None)
            out.update({role+'_'+k:v for k,v in read(c).items()})
            p.join(15)
            assert p.exitcode==0
        print(seed,arm,round(time.monotonic()-start,2),int(out['log'][:,-1].sum()),flush=True)
        return out
    finally:
        for c,p in workers.values():
            c.close()
            if p.is_alive():p.terminate()
            p.join()

if __name__=='__main__':
    bank=check()
    root=Path(sys.argv[1])
    root.mkdir(exist_ok=True)
    for seed in map(int,sys.argv[2:]):
        assert seed==14201 or 14101<=seed<=14130
        for arm in ARMS:
            dest=root/f'{seed}-{arm}.npz'
            if dest.exists():continue
            data=train(seed,arm,bank,200000 if seed!=14201 else 3000)
            temp=dest.with_suffix('.tmp.npz')
            np.savez_compressed(temp,**data)
            temp.replace(dest)
