"""K2 extension: bidirectional private-query signaling game, strict scalar reward.
Beta sees only query, Alpha only state and question token; Beta sees query and answer.
No preset meanings; question and answer symbols sampled by independent policies.
"""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,torch as t,itertools,json
from pathlib import Path
R=Path(__file__).parent;t.set_num_threads(1);t.use_deterministic_algorithms(True);E=t.nn.functional.one_hot
X=np.array(list(itertools.product(range(4),repeat=3)));xx=t.tensor(X);obs=E(xx,4).float().flatten(-2);tr=X.sum(1)%4!=0;seeds=list(range(1701,1713));n=len(seeds);B=64

def init(dims,offset):
 p=[]
 for j,(i,o) in enumerate(zip(dims[:-1],dims[1:])):
  w=[];b=[]
  for s in seeds:
   g=t.Generator().manual_seed(s+offset+100000*j);w.append((t.rand(i,o,generator=g)*2-1)/i**.5);b.append((t.rand(1,o,generator=g)*2-1)/i**.5)
  p.extend([t.stack(w).requires_grad_(),t.stack(b).requires_grad_()])
 return p

def net(x,p):return (x.bmm(p[0])+p[1]).tanh().bmm(p[2])+p[3]
def sample(z,gs):
 q=z.softmax(-1);lp=z.log_softmax(-1);a=t.stack([t.multinomial(p.reshape(-1,p.shape[-1]),1,generator=g).reshape(p.shape[:-1]) for p,g in zip(q.detach(),gs)]);return a,lp.gather(-1,a[...,None]).squeeze(-1),-(q*lp).sum(-1)

def run(Q):
 tag=f'dialogue_q{Q}';pa=init([12+Q,64,4],1000);pq=init([3,24,Q],2000);pb=init([7,48,4],3000);opt=t.optim.Adam(pa+pq+pb,lr=.008);rs=[np.random.default_rng(s+10000) for s in seeds];ga=[t.Generator().manual_seed(s+20000) for s in seeds];gq=[t.Generator().manual_seed(s+30000) for s in seeds];gb=[t.Generator().manual_seed(s+40000) for s in seeds];raw=[]
 for _ in range(1500):
  ix=np.stack([r.choice(np.flatnonzero(tr),B) for r in rs]);query=t.tensor(np.stack([r.integers(3,size=B) for r in rs]));v=E(query,3).float();q,lq,eq=sample(net(v,pq),gq);a,la,ea=sample(net(t.cat([obs[ix],E(q,Q).float()],-1),pa),ga);pred,lb,eb=sample(net(t.cat([v,E(a,4).float()],-1),pb),gb);target=xx[ix].gather(-1,query[...,None]).squeeze(-1);r=(pred==target).float();adv=r-r.mean(1,keepdim=True);loss=-(adv*(lq+la+lb)).mean(1)-.012*(eq+ea+eb).mean(1);opt.zero_grad();loss.sum().backward();opt.step();raw.append(np.stack([ix,query.numpy(),q.numpy(),a.numpy(),pred.numpy()],-1).astype('uint8'))
 with t.no_grad():
  st=np.repeat(np.arange(64),3);query=t.tensor(np.tile(np.arange(3),64)).expand(n,-1);v=E(query,3).float();q=net(v,pq).argmax(-1);target=X[st,query[0].numpy()];results=[];outputs={}
  for mode in ['actual','constant','swapped','random_answer']:
   if mode=='actual':qt=q
   elif mode=='constant':qt=t.zeros_like(q)
   elif mode=='swapped':qt=q.reshape(n,64,3).roll(1,-1).reshape(n,-1)
   else:qt=q
   a=net(t.cat([obs[st].expand(n,-1,-1),E(qt,Q).float()],-1),pa).argmax(-1)
   if mode=='random_answer':a=t.tensor(np.stack([np.random.default_rng(s+50000).integers(4,size=len(st)) for s in seeds]))
   p=net(t.cat([v,E(a,4).float()],-1),pb).argmax(-1);outputs[mode+'_question']=qt.numpy();outputs[mode+'_answer']=a.numpy();outputs[mode+'_prediction']=p.numpy()
   for i,s in enumerate(seeds):
    fit=(p[i].numpy()==target);results.append(dict(seed=s,mode=mode,train=float(fit[tr[st]].mean()),test=float(fit[~tr[st]].mean()),full=float(fit.mean()),question_vocabulary=len(set(q[i].tolist())),query_token=q[i,:3].tolist(),per_query_test=[float(fit[(~tr[st])&(query[i].numpy()==j)].mean()) for j in range(3)]))
  # complete intervention table: receiver's decoded answer for all private queries and wire answers
  table=[];answer=[]
  for qv in range(Q):answer.append(net(t.cat([obs.expand(n,-1,-1),E(t.full((n,64),qv),Q).float()],-1),pa).argmax(-1).numpy())
  for av in range(4):table.append(net(t.cat([E(t.arange(3).expand(n,-1),3).float(),E(t.full((n,3),av),4).float()],-1),pb).argmax(-1).numpy())
 np.savez_compressed(R/'logs'/f'{tag}.npz',state=X,train=tr,seeds=seeds,events=np.array(raw),answer_intervention=np.stack(answer,1),receiver_intervention=np.stack(table,1),**outputs);np.savez_compressed(R/'models'/f'{tag}.npz',**{f'{k}{j}':v.detach().numpy() for k,ps in [('a',pa),('q',pq),('b',pb)] for j,v in enumerate(ps)});(R/'results'/f'{tag}.json').write_text(json.dumps(results,indent=2));print(tag,{mode:float(np.mean([r['test'] for r in results if r['mode']==mode])) for mode in ['actual','constant','swapped','random_answer']},'perfect',sum(r['mode']=='actual' and r['full']==1 for r in results),flush=True)
if __name__=='__main__':
 for Q in (1,2,4):run(Q)
