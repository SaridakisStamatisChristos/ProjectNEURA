import json,multiprocessing as mp,sys,time
from pathlib import Path
import numpy as np
from policy import worker
from world import observe,score,packet,render
from controls import run

def batch(seed,phase,index,targets,n):
    rng=lambda stream:np.random.default_rng([seed,phase,index,stream])
    t=rng(1).choice(targets,n) if phase==1 else np.tile(targets,64)[index*100:index*100+n]
    tray=rng(2).permuted(np.tile(np.arange(64),(n,1)),axis=1)
    return t,tray,render(t,rng(3)),render(tray,rng(4))

def get(c):
    if not c.poll(30):raise TimeoutError()
    return c.recv()

def execute(seed,root):
    start=time.monotonic()
    targets=json.loads(Path('../NEURA_V/manifest.json').read_text())[str(seed)]['train']
    ctx=mp.get_context('spawn')
    workers=[]
    records={}
    def save(name,x):records.setdefault(name,[]).append(x)
    try:
        for i,role in enumerate(['sender','receiver']):
            a,b=ctx.Pipe()
            p=ctx.Process(target=worker,args=(b,role,np.random.SeedSequence([seed,91+i]).generate_state(4)))
            p.start()
            b.close()
            workers.append((a,p))
        sender,receiver=[c for c,p in workers]
        for phase,total in [(1,50000),(2,2560)]:
            mode='train' if phase==1 else 'eval'
            for startrow in range(0,total,100):
                n=min(100,total-startrow)
                idx=startrow//100
                t,tray,x,y=batch(seed,phase,idx,targets,n)
                sender.send((mode,observe('sender',dict(image=x),n)))
                m=packet(get(sender),n)
                save(mode+'_wire',m)
                save(mode+'_target',t)
                save(mode+'_tray',tray)
                variants={mode:m}
                if phase==2:
                    variants['shuffle']=np.random.default_rng([seed,88,idx]).permutation(m)
                    variants['constant']=np.zeros_like(m)
                for name,msg in variants.items():
                    receiver.send((mode,observe('receiver',dict(tray=y,wire=msg),n)))
                    action=get(receiver)
                    reward=score(tray,t,action)
                    save(name+'_action',action)
                    save(name+'_reward',reward)
                    if phase==1:
                        for c,p in workers:c.send(('reward',reward))
        data={k:np.concatenate(v).astype('u1') for k,v in records.items()}
        for name,(c,p) in zip(['sender','receiver'],workers):
            c.send(('finish',None))
            data.update({name+'_'+k:v for k,v in get(c).items()})
            p.join(10)
            assert p.exitcode==0
        np.savez_compressed(root/f'{seed}.npz',**data)
        print(seed,round(time.monotonic()-start,2),[int(data[k+'_reward'].sum()) for k in ('train','eval','shuffle','constant')],flush=True)
    finally:
        for c,p in workers:
            c.close()
            if p.is_alive():p.terminate()
            p.join()

if __name__=='__main__':
    run()
    root=Path(sys.argv[1])
    root.mkdir(exist_ok=True)
    for seed in map(int,sys.argv[2:]):
        assert 14001<=seed<=14005 and not (root/f'{seed}.npz').exists()
        execute(seed,root)
