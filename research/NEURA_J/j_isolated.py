"""Spawned processes; environment sends only private observation to Alpha, message to Beta, scalar reward to both. Fixed-size batches. No shared agent parameters."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from multiprocessing import get_context
from pathlib import Path
import numpy as np, itertools, json, time
R=Path(__file__).parent; X=np.array(list(itertools.product(range(4),repeat=3))); tr=X.sum(1)%4!=0; train=np.flatnonzero(tr)

def agent(conn,seed,role):
 import torch as t
 t.set_num_threads(1);t.manual_seed(seed);net=t.nn.Sequential(t.nn.Linear(12,64),t.nn.Tanh(),t.nn.Linear(64,12));opt=t.optim.Adam(net.parameters(),lr=.008)
 while True:
  op,payload=conn.recv()
  if op=='stop':conn.send({k:v.detach().numpy() for k,v in net.state_dict().items()});break
  assert op in ('act','eval') and payload.ndim==2 and payload.shape[1]==3 and np.all((payload>=0)&(payload<4))
  inp=t.nn.functional.one_hot(t.tensor(payload).long(),4).float().flatten(1);logits=net(inp).reshape(-1,3,4);dist=t.distributions.Categorical(logits=logits);a=dist.sample() if op=='act' else logits.argmax(-1);conn.send(a.detach().numpy())
  if op=='act':
   op2,rr=conn.recv();assert op2=='reward' and rr.shape==(len(payload),) and np.all((rr==0)|(rr==1));r=t.tensor(rr).float();adv=r-r.mean();ent=dist.entropy().sum(-1).mean() if role=='alpha' else dist.entropy().mean();loss=-(adv*dist.log_prob(a).sum(-1)).mean()-.02*ent;opt.zero_grad();loss.backward();opt.step();conn.send('ok')
 conn.close()

def run(seed):
 ctx=get_context('spawn');pa,ca=ctx.Pipe();pb,cb=ctx.Pipe();a=ctx.Process(target=agent,args=(ca,seed+1000,'alpha'));b=ctx.Process(target=agent,args=(cb,seed+2000,'beta'));a.start();b.start();ca.close();cb.close();rng=np.random.default_rng(seed);events=[]
 def get(c):
  if not c.poll(30):raise TimeoutError('agent timeout')
  return c.recv()
 try:
  for i in range(900):
   ix=rng.choice(train,64);y=X[ix];pa.send(('act',y));m=get(pa);pb.send(('act',m));p=get(pb);r=(p==y).all(1).astype('uint8');pa.send(('reward',r));pb.send(('reward',r));assert get(pa)==get(pb)=='ok';events.append(np.column_stack([ix,m,p,r]).astype('uint8'))
  pa.send(('eval',X));m=get(pa);pb.send(('eval',m));p=get(pb);pb.send(('eval',np.zeros_like(m)));z=get(pb);pa.send(('stop',None));pb.send(('stop',None));aw=get(pa);bw=get(pb);np.savez_compressed(R/'models'/f'isolated_{seed}.npz',**{f'{k}.{n}':v for k,d in [('a',aw),('b',bw)] for n,v in d.items()});np.savez_compressed(R/'logs'/f'isolated_{seed}.npz',events=events,state=X,train=tr,message=m,prediction=p,ablation=z)
  return dict(seed=seed,train=float((p[tr]==X[tr]).all(1).mean()),test=float((p[~tr]==X[~tr]).all(1).mean()),full=float((p==X).all(1).mean()),ablation=float((z==X).all(1).mean()),alpha_pid=a.pid,beta_pid=b.pid,parent_pid=os.getpid())
 finally:
  for proc in (a,b):
   proc.join(5)
   if proc.is_alive():proc.terminate();proc.join()
if __name__=='__main__':
 rows=[]
 for s in range(401,406):
  r=run(s);rows.append(r);print(r,flush=True)
 (R/'results/isolated.json').write_text(json.dumps(rows,indent=2))
