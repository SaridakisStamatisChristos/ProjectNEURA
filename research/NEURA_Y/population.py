"""Private per-slot policies. Slots select workers and are never policy inputs."""
from world import ROOT,save,np
from roles import Policy
import multiprocessing as mp
import sys,time

def worker(pipe,seed,side,rate):
    agents={}
    while True:
        command=pipe.recv()
        if command is None:return
        if isinstance(command,dict):
            for slot,(epoch,weights) in command.items():
                policy=Policy([seed,51+side,slot,epoch],{'w':(12,4) if side else (4,12)})
                if weights is not None:policy.w['w']=weights.copy()
                agents[slot]=policy
            continue
        if command=='snapshot':
            pipe.send(np.stack([agents[j].w['w'] for j in range(len(agents))]))
            continue
        slot,obs=command
        p=agents[slot]
        if side:
            obs=np.eye(4,dtype='f')[obs].reshape(-1,12)
        a,d=p.draw((obs@p.w['w']).reshape(-1,4))
        pipe.send(a if side else a.reshape(-1,3))
        reward=pipe.recv()
        p.update({'w':obs.T@(d.reshape(len(obs),-1)*((reward[:,None]-p.base)/len(obs)))},reward,rate)

ARMS=('stable','reset','shuffle')
BATCH=50
def schedule(s,arm,n,limit=4):
    r=np.random.default_rng([s,53])
    partner=np.random.default_rng([s,54])
    for j in range(n//BATCH):
        if arm=='grow':
            a=b=0
            stage=min(2,4*j*BATCH//n)
            width=stage+2
        elif arm=='adapt':
            a=b=stage=0
            width=limit
        else:
            width=4
            stage=max(0,1+(j*BATCH-2*n//5)//(3*n//20))
            a=j%6
            b=a//3*3+(a+j//6)%3
            if arm=='shuffle':
                if a==0:perm=partner.permutation(6)
                if stage:b=int(perm[a])
        yield stage,a,b,r.integers(width,size=BATCH,dtype='u1')

def replacements(stage,arm):
    if stage==0 or arm=='reset':return list(range(12))
    return list(range(3*(stage-1),3*stage))

def play(s,arm,n,initial=None,width=4):
    ctx=mp.get_context('spawn')
    workers=[]
    logs=[]
    before=[]
    after=[]
    previous=-1
    try:
        for side in range(2):
            a,b=ctx.Pipe()
            proc=ctx.Process(target=worker,args=(b,s,side,.09 if arm in ARMS and s>=17300 else .03))
            proc.start()
            b.close()
            workers.append((a,proc))
        A,B=[a for a,p in workers]
        def snap():
            for pipe in A,B:pipe.send('snapshot')
            return [A.recv(),B.recv()]
        for stage,a,b,x in schedule(s,arm,n,width):
            if stage!=previous:
                if previous!=-1:after.append(snap())
                if arm in ARMS:
                    slots=replacements(stage,arm)
                    for side,pipe in enumerate([A,B]):
                        pipe.send({i//2:(stage,None) for i in slots if i%2==side})
                elif stage==0:
                    for side,pipe in enumerate([A,B]):
                        pipe.send({0:(0,None if initial is None else initial[side])})
                before.append(snap())
                previous=stage
            A.send((a,np.eye(4,dtype='f')[x]))
            msg=A.recv()
            assert msg.shape==(BATCH,3) and msg.dtype==np.uint8 and msg.max()<4
            B.send((b,msg))
            y=B.recv()
            assert y.shape==(BATCH,) and y.dtype==np.uint8 and y.max()<4
            reward=(x==y).astype('f')
            A.send(reward)
            B.send(reward)
            logs.append(np.column_stack([np.full(BATCH,k) for k in (stage,a,b)]+[x,msg,y,reward]).astype('u1'))
        after.append(snap())
        for pipe,p in workers:
            pipe.send(None)
            p.join(15)
            assert p.exitcode==0
        out={'log':np.vstack(logs)}
        for key,states in [('pre',before),('post',after)]:
            for i,side in enumerate('AB'):out[key+side]=np.stack([v[i] for v in states])
        return out
    finally:
        for pipe,p in workers:
            pipe.close()
            if p.is_alive():p.terminate()
            p.join()

def run(s):
    assert s in range(17601,17606) or s in range(17201,17206) or s in range(17301,17331)
    n=50000 if s<17300 or s>=17600 else 200000
    for arm in (ARMS if s>=17600 else (*ARMS,'grow')):
        start=time.monotonic()
        path=ROOT/f'{s}-{arm}.npz'
        if path.exists():continue
        d=play(s if arm!='grow' else s+200,arm,n)
        save(path,**d)
        print(s,arm,round(time.monotonic()-start,2),float(d['log'][-n//10:,-1].mean()),flush=True)

if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    for s in map(int,sys.argv[1:]):run(s)
