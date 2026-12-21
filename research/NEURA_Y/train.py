from world import *
from roles import sender,listener
import multiprocessing as mp,sys,time

def read(pipe,n):
    if not pipe.poll(60):raise TimeoutError
    v=pipe.recv()
    if type(v)!=np.ndarray or v.shape!=(n,) or v.dtype!=np.uint8 or v.max()>3:raise ValueError('bad wire')
    return v

def train(s,arm,n):
    start=time.monotonic()
    ctx=mp.get_context('spawn')
    workers=[]
    x,q,clear=stream(s,n)
    t=truth(x,q)
    aview,bview=views(x,q,clear)
    logs=[]
    last=np.zeros(100,'u1')
    try:
        for i,func in enumerate([sender,listener]):
            a,b=ctx.Pipe()
            p=ctx.Process(target=func,args=(b,[s,21+i],arm))
            p.start()
            b.close()
            workers.append((a,p))
        A,B=[a for a,p in workers]
        for j in range(0,n,100):
            sl=slice(j,j+100)
            A.send(aview[sl])
            first=read(A,100)
            B.send((bview[sl],first))
            if arm=='one':mid=read(A,100)
            else:
                proposed=read(B,100)
                mid=proposed if arm=='talk' else np.zeros_like(first) if arm=='dummy' else last
                last=proposed
                A.send(mid)
            end=read(A,100)
            B.send((mid,end))
            chosen=read(B,100)
            reward=(chosen==t[sl]).astype('f')
            A.send(reward)
            B.send(reward)
            logs.append(np.column_stack([first,mid,end,chosen,reward,mid if arm=='one' else proposed]).astype('u1'))
        out={'log':np.vstack(logs)}
        for name,(pipe,p) in zip('AB',workers):
            pipe.send(None)
            out.update({name+k:v for k,v in pipe.recv().items()})
            p.join(15)
            assert p.exitcode==0
        print(s,arm,round(time.monotonic()-start,2),int(out['log'][:,4].sum()),flush=True)
        return out
    finally:
        for pipe,p in workers:
            pipe.close()
            if p.is_alive():p.terminate()
            p.join()

if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    for s in map(int,sys.argv[1:]):
        assert s in PILOT or s in TEST
        for arm in ARMS:
            dest=ROOT/f'{s}-{arm}.npz'
            if not dest.exists():save(dest,**train(s,arm,50000 if s in PILOT else 200000))
