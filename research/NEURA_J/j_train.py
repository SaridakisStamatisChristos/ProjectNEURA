import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import torch as t, numpy as np, itertools, json, time, sys
from pathlib import Path
R=Path(__file__).parent; t.set_num_threads(1);t.use_deterministic_algorithms(True)
X=np.array(list(itertools.product(range(4),repeat=3))); seeds=list(range(201,231)); N=len(seeds); B=64

def split(kind,seed):
 if kind=='modular':return X.sum(1)%4!=0
 if kind=='pair':return X[:,0]!=X[:,1]
 m=np.ones(64,bool);m[np.random.default_rng(seed+90000).permutation(64)[:16]]=False;return m

def init(dims,offset):
 # independently seeded model parameter streams per seed and per agent
 P=[]
 for i,o in zip(dims[:-1],dims[1:]):
  ws=[];bs=[]
  for s in seeds:
   g=t.Generator().manual_seed(s+offset+100000*i+o);ws.append((t.rand(i,o,generator=g)*2-1)/i**.5);bs.append((t.rand(1,o,generator=g)*2-1)/i**.5)
  P.extend([t.stack(ws).requires_grad_(),t.stack(bs).requires_grad_()])
 return P

def net(x,p):return (x.bmm(p[0])+p[1]).tanh().bmm(p[2])+p[3]
def one(x):return t.nn.functional.one_hot(x,4).float().flatten(-2)
def fit(x,m,p,tr):
 # training-only observer; maximize slotwise training fit, deterministic tie break
 best=None
 for perm in itertools.permutations(range(3)):
  ds=[];z=np.full_like(x,-1)
  for j,k in enumerate(perm):
   d={int(s):int(np.bincount(x[tr & (m[:,j]==s),k],minlength=4).argmax()) for s in np.unique(m[tr,j])};ds.append(d);z[:,k]=[d.get(int(s),-1) for s in m[:,j]]
  score=(z[tr]==x[tr]).sum()
  if best is None or score>best[0]:best=(score,perm,ds,z)
 _,perm,ds,z=best
 return dict(perfect=bool(np.all(z==x) and np.all(p==x) and all(len(d)==4 and len(set(d.values()))==4 for d in ds)),observer_test=float((z[~tr]==x[~tr]).all(1).mean()),perm=perm,dictionary=ds)

def run(kind,obs,reward='shaped',steps=900):
 name=f'{kind}_{obs}_{reward}';start=time.time();tr=np.stack([split(kind,s) for s in seeds]); idx=np.stack([np.flatnonzero(m) for m in tr]); rng=[np.random.default_rng(s+30303) for s in seeds];
 # individual random generators for actions, separate from data stream
 ga=[t.Generator().manual_seed(s+11111) for s in seeds];gb=[t.Generator().manual_seed(s+22222) for s in seeds];
 xx=t.tensor(X);allx=(one(xx) if obs=='factor' else t.eye(64)).expand(N,-1,-1);pa=init([allx.shape[-1],64,12],1000);pb=init([12,64,12],2000);opt=t.optim.Adam(pa+pb,lr=.008)
 raw=[];rows=[]
 def sample(logits,gens):
  probs=logits.softmax(-1); ids=t.stack([t.multinomial(p.reshape(-1,4),1,generator=g).reshape(p.shape[:-1]) for p,g in zip(probs.detach(),gens)]); lp=logits.log_softmax(-1);return ids,lp.gather(-1,ids[...,None]).squeeze(-1).sum(-1),-(probs*lp).sum(-1)
 for step in range(1,steps+1):
  ix=np.stack([q[r.integers(48,size=B)] for r,q in zip(rng,idx)]);y=xx[ix]; a=net(allx[t.arange(N)[:,None],ix],pa).reshape(N,B,3,4);m,la,ea=sample(a,ga); b=net(one(m),pb).reshape(N,B,3,4);p,lb,eb=sample(b,gb);rr=(p==y).float();r=rr.mean(-1) if reward=='shaped' else rr.prod(-1); adv=r-r.mean(1,keepdim=True); loss=-(adv*(la+lb)).mean(1)-.02*(ea.sum(-1).mean(1)+eb.mean((1,2)));opt.zero_grad();loss.sum().backward();opt.step();raw.append(np.stack([ix,m[:,:,0].numpy(),m[:,:,1].numpy(),m[:,:,2].numpy(),p[:,:,0].numpy(),p[:,:,1].numpy(),p[:,:,2].numpy()],-1).astype('uint8'))
  if step in (450,900) or step==steps:
   with t.no_grad():
    mm=net(allx,pa).reshape(N,64,3,4).argmax(-1); pp=net(one(mm),pb).reshape(N,64,3,4).argmax(-1)
    mp=mm.numpy();pr=pp.numpy()
    for i,s in enumerate(seeds):
     row=dict(condition=name,seed=s,step=step,train=float((pr[i,tr[i]]==X[tr[i]]).all(1).mean()),test=float((pr[i,~tr[i]]==X[~tr[i]]).all(1).mean()),full=float((pr[i]==X).all(1).mean()),unique=int(len(np.unique(mp[i],axis=0))),**fit(X,mp[i],pr[i],tr[i]));rows.append(row)
    np.savez_compressed(R/'models'/f'{name}_{step}.npz',**{f'a{i}':v.detach().numpy() for i,v in enumerate(pa)},**{f'b{i}':v.detach().numpy() for i,v in enumerate(pb)})
    np.savez_compressed(R/'logs'/f'{name}_{step}_eval.npz',state=X,train=tr,message=mp,prediction=pr,seeds=seeds)
   print(name,step,'test',np.mean([r['test'] for r in rows if r['step']==step]),'perfect',sum(r['perfect'] for r in rows if r['step']==step),flush=True)
 np.savez_compressed(R/'logs'/f'{name}_train.npz',events=np.stack(raw),seeds=seeds);(R/'results'/f'{name}.json').write_text(json.dumps(rows,indent=2)); print('seconds',time.time()-start,flush=True)
if __name__=='__main__':
 for k in sys.argv[1:] or ['modular:factor','modular:opaque','random:factor','random:opaque','pair:factor','pair:opaque']:
  run(*k.split(':'))
