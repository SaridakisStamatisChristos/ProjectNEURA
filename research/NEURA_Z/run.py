from scenes import *
from agents import Policy
import multiprocessing as mp,time

def learner(conn,role,s,arm,steps):
    model=Policy(role,[s,5+int(role=='receiver')],{'binary':'6','skew':'3'}.get(arm,arm))
    if arm=='binary' and role=='sender':
        for d in (model.w,model.m,model.v):d['out']=d['out'][:,:2].copy()
    if role=='receiver':model.bank=conn.recv()
    half={}
    for i in range(steps):
        x=conn.recv()
        conn.send(model.emit(x) if role=='sender' else model.select(*x))
        model.learn(conn.recv())
        if i+1==steps//2 and arm=='3':half={'half_'+k:v.copy() for k,v in model.w.items()}
    conn.send({role+'_'+k:v for k,v in {**model.w,**half}.items()})

def get(c):
    if not c.poll(90):raise TimeoutError
    return c.recv()

def train(s,arm,n):
    ctx=mp.get_context('spawn')
    workers={}
    log=[]
    images=bank()
    perm=rng(s,4).permutation(64)
    index=perm.argsort().astype('u1')
    try:
        for role in ('receiver','sender'):
            if role=='sender' and arm=='silent':continue
            local,remote=ctx.Pipe()
            p=ctx.Process(target=learner,args=(remote,role,s,arm,n//100))
            p.start()
            remote.close()
            workers[role]=(local,p)
        listener=workers['receiver'][0]
        listener.send(images[perm])
        for target,tray in schedule(s,n,arm):
            if arm=='silent':m=np.zeros((100,3),'u1')
            else:
                sender=workers['sender'][0]
                sender.send(images[target])
                m=get(sender)
            assert m.dtype==np.uint8 and m.shape==(100,6 if arm=='binary' else 3) and m.max()<(2 if arm=='binary' else 4)
            listener.send((index[tray],m))
            y=get(listener)
            assert y.shape==(100,) and y.dtype.kind in 'iu' and y.min()>=0 and y.max()<64
            success=(y==(tray==target[:,None]).argmax(1)).astype('f')
            for c,_ in workers.values():c.send(success)
            log.append(np.column_stack((target,m,y,success)).astype('u1'))
        out={'log':np.concatenate(log)}
        for c,p in workers.values():
            out.update(get(c))
            p.join(15)
            assert p.exitcode==0
        return out
    finally:
        for c,p in workers.values():
            c.close()
            if p.is_alive():p.terminate()
            p.join()

if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    for s in map(int,sys.argv[1:]):
        assert s in PILOT or s in TEST
        for arm in ARMS:
            dest=ROOT/f'{s}-{arm}.npz'
            if dest.exists():continue
            start=time.monotonic()
            d=train(s,arm,50000 if s in PILOT else 200000)
            save(dest,d)
            print(s,arm,round(time.monotonic()-start,2),int(d['log'][:,-1].sum()),flush=True)
