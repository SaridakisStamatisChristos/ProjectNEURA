"""Matched six-bit categorical channel. Exact expected reward is model-assisted."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import itertools,json,numpy as np,torch as t
from pathlib import Path
R=Path(__file__).parent;t.set_num_threads(1);t.use_deterministic_algorithms(True);E=t.nn.functional.one_hot
X=np.array(list(itertools.product(range(4),repeat=3)));tr=X.sum(1)%4!=0;obs=E(t.tensor(X),4).float().flatten(-2);Y=t.tensor(X);seeds=list(range(2401,2409));N=len(seeds);steps=600;idx=np.flatnonzero(tr);S=len(idx);digits=np.array([16,4,1]);M=64
# Message enumeration uses the same base-4 indices as bitstring 0..63.
ham=np.array([[(i^j).bit_count() for j in range(M)] for i in range(M)])
def transition(p):return t.tensor((p**ham*(1-p)**(6-ham)),dtype=t.float32)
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
 p=z.softmax(-1);lp=z.log_softmax(-1);a=t.stack([t.multinomial(q.reshape(-1,q.shape[-1]),1,generator=g).reshape(q.shape[:-1]) for q,g in zip(p.detach(),gs)]);return a,lp.gather(-1,a[...,None]).squeeze(-1),-(p*lp).sum(-1)
def run(mode,noise):
 tag=f'noise_{mode}_{int(noise*100)}';pa=init([12,48,12],1000);pb=init([12,48,12],2000);opt=t.optim.Adam(pa+pb,lr=.012);ga=[t.Generator().manual_seed(s+20000) for s in seeds];gb=[t.Generator().manual_seed(s+30000) for s in seeds];gn=[np.random.default_rng(s+40000) for s in seeds];events=[];trace=[];y=Y[idx].expand(N,-1,-1);wire_all=obs.expand(N,-1,-1);T=transition(noise)
 for step in range(steps):
  z=net(obs[idx].expand(N,-1,-1),pa).reshape(N,S,3,4);soft=z.softmax(-1)
  if mode=='exact':
   # marginalize transmitter, BSC, receiver; target visible only to environment objective
   tx=soft[:,:,0,X[:,0]]*soft[:,:,1,X[:,1]]*soft[:,:,2,X[:,2]];rx=tx@T
   b=net(wire_all,pb).reshape(N,M,3,4).softmax(-1);r=b[:,None].expand(N,S,M,3,4).gather(-1,y[:,:,None,:,None].expand(N,S,M,3,1)).squeeze(-1).prod(-1);score=(rx*r).sum(-1).mean(1);h=-(soft*soft.clamp_min(1e-12).log()).sum(-1).mean((1,2));loss=-(score+.008*h).sum();events.append(np.concatenate([soft.detach().numpy().reshape(N,-1),b.detach().numpy().reshape(N,-1)],1).astype('float16'));trace.append(score.detach().numpy())
  else:
   mask=t.tensor(np.stack([sum(((g.random((S,3))<noise).astype('int64')<<bit) for bit in range(2)) for g in gn]))
   if mode=='reward':
    a,la,ea=sample(z,ga);rx=a^mask;p=net(E(rx,4).float().flatten(-2),pb).reshape(N,S,3,4);pred,lb,eb=sample(p,gb);r=(pred==y).all(-1).float();adv=r-r.mean(1,keepdim=True);loss=(-(adv*(la.sum(-1)+lb.sum(-1))).mean(1)-.008*(ea.sum(-1)+eb.sum(-1)).mean(1)).sum()
   else:
    a=soft.argmax(-1);rx=a^mask;v=(E(rx,4).float()+soft-soft.detach()).flatten(-2);p=net(v,pb).reshape(N,S,3,4);pred=p.detach().argmax(-1);r=(pred==y).all(-1).float();loss=t.nn.functional.cross_entropy(p.reshape(-1,4),y.reshape(-1))*N
   trace.append(r.mean(1).numpy());events.append(np.concatenate([a.numpy(),rx.numpy(),pred.numpy()],-1).astype('uint8'))
  opt.zero_grad();loss.backward();opt.step()
 with t.no_grad():
  messages=net(wire_all,pa).reshape(N,M,3,4).argmax(-1).numpy();dec=net(wire_all,pb).reshape(N,M,3,4).argmax(-1).numpy();mids=messages@digits;rows=[]
  for i,s in enumerate(seeds):
   correct=(dec[i][None]==X[:,None]).all(-1);field=(dec[i][None]==X[:,None]).mean(-1);counts=np.unique(mids[i],return_counts=True)[1]/64;ent=float(-(counts*np.log2(counts)).sum());
   for p in (0.,.01,.05,.1,.2):
    Tn=transition(p).numpy()[mids[i]];exact=(Tn*correct).sum(1);fields=(Tn*field).sum(1);rows.append(dict(seed=s,eval_noise=p,train=float(exact[tr].mean()),test=float(exact[~tr].mean()),test_field=float(fields[~tr].mean()),entropy=ent,unique=len(counts)))
 np.savez_compressed(R/'logs'/f'{tag}.npz',states=X,train=tr,seeds=seeds,messages=messages,decoder=dec,events=np.stack(events),trace=np.array(trace));np.savez_compressed(R/'models'/f'{tag}.npz',**{f'{k}{j}':v.detach().numpy() for k,ps in [('a',pa),('b',pb)] for j,v in enumerate(ps)});(R/'results'/f'{tag}.json').write_text(json.dumps(rows,indent=2));print(tag,[(p,round(np.mean([r['test'] for r in rows if r['eval_noise']==p]),4)) for p in (0.,.05,.2)],flush=True)
if __name__=='__main__':
 for mode in ('reward','ste','exact'):
  for p in (0.,.05):run(mode,p)
