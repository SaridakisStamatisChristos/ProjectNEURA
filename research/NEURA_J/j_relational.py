"""Exploratory two-node directed graph game; autoregressive symbols and explicit EOS; no assigned semantic tokens."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import itertools,json,numpy as np,torch as t
R=Path(__file__).parent;t.set_num_threads(1);t.use_deterministic_algorithms(True);E=t.nn.functional.one_hot
X=np.array(list(itertools.product(range(4),repeat=3)));tr=X.sum(1)%4!=0;idx=np.flatnonzero(tr);n=10;b=64;L=5;seeds=list(range(601,611));X_t=t.tensor(X);obs=t.cat([E(X_t[:,:2],4).float().flatten(1),(X_t[:,2:3]&1).float(),((X_t[:,2:3]>>1)&1).float()],-1)
def init(dims,offset):
 p=[]
 for i,o in dims:
  ww=[];bb=[]
  for s in seeds:
   g=t.Generator().manual_seed(s+offset+100000*i+o);ww.append((t.rand(i,o,generator=g)*2-1)/i**.5);bb.append((t.rand(1,o,generator=g)*2-1)/i**.5)
  p += [t.stack(ww).requires_grad_(),t.stack(bb).requires_grad_()]
 return p
def sample(z,gs,training):
 q=z.softmax(-1);lp=z.log_softmax(-1);a=t.stack([t.multinomial(p.reshape(-1,p.shape[-1]),1,generator=g).reshape(p.shape[:-1]) for p,g in zip(q.detach(),gs)]) if training else z.argmax(-1);return a,lp.gather(-1,a[...,None]).squeeze(-1),-(q*lp).sum(-1)
def sender(v,p,gs,training):
 h=(v.bmm(p[0])+p[1]).tanh();alive=t.ones(h.shape[:2],dtype=t.bool);msgs=[];lp=t.zeros_like(alive,dtype=t.float32);en=lp.clone();ln=lp.clone()
 for j in range(L):
  z=h.bmm(p[4])+p[5];a,l,e=sample(z,gs,training);a=t.where(alive,a,4);lp=lp+l*alive;en=en+e*alive;alive=alive&(a!=4);ln=ln+alive;msgs.append(a);h=(t.cat([h,E(a,5).float()],-1).bmm(p[2])+p[3]).tanh()
 return t.stack(msgs,-1),lp,en,ln
def receiver(m,p,gs,training):
 v=E(m,5).float().flatten(-2);z=((v.bmm(p[0])+p[1]).tanh().bmm(p[2])+p[3]).reshape(n,m.shape[1],3,4);a,l,e=sample(z,gs,training);return a,l.sum(-1),e.mean(-1)
for cost in (0.,.03):
 name=f'relational_{int(cost*100)}';pa=init([(10,32),(37,32),(32,5)],1000);pb=init([(25,64),(64,12)],2000);opt=t.optim.Adam(pa+pb,lr=.008);rs=[np.random.default_rng(s+3000) for s in seeds];ga=[t.Generator().manual_seed(s+1000) for s in seeds];gb=[t.Generator().manual_seed(s+2000) for s in seeds];raw=[]
 for step in range(900):
  ix=np.stack([r.choice(idx,b) for r in rs]);y=X_t[ix];m,la,ea,ln=sender(obs[ix],pa,ga,True);p,lb,eb=receiver(m,pb,gb,True);r=(p==y).float().mean(-1);ra=r-cost*ln;adv=ra-ra.mean(1,keepdim=True);ad=r-r.mean(1,keepdim=True);loss=-(adv*la+ad*lb).mean(1)-.02*(ea.mean(1)+eb.mean(1));opt.zero_grad();loss.sum().backward();opt.step();raw.append(np.concatenate([ix[...,None],m.numpy(),p.numpy()],-1).astype('uint8'))
 with t.no_grad():
  m,_,_,ln=sender(obs.expand(n,-1,-1),pa,ga,False);p,_,_=receiver(m,pb,gb,False);m=m.numpy();p=p.numpy();ln=ln.numpy();rows=[dict(seed=s,train=float((p[i,tr]==X[tr]).all(1).mean()),test=float((p[i,~tr]==X[~tr]).all(1).mean()),length=float(ln[i].mean()),unique=int(len(np.unique(m[i],axis=0))),length_hist=np.bincount(ln[i].astype(int),minlength=6).tolist()) for i,s in enumerate(seeds)]
 np.savez_compressed(R/'logs'/f'{name}.npz',state=X,observations=obs.numpy(),train=tr,message=m,prediction=p,length=ln,events=np.stack(raw),seeds=seeds);np.savez_compressed(R/'models'/f'{name}.npz',**{f'{k}{j}':v.detach().numpy() for k,ps in [('a',pa),('b',pb)] for j,v in enumerate(ps)});(R/'results'/f'{name}.json').write_text(json.dumps(rows,indent=2));print(name,[(k,float(np.mean([r[k] for r in rows]))) for k in ('train','test','length','unique')],flush=True)
