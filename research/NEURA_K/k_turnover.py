"""Reward-only alternating turnover, no supervised imitation or gradients across channel.
Initial source is one of 7 historical learned codes or randomized state-shuffle baseline.
Each generation fresh receiver learns from previous sender, then fresh sender learns from new frozen receiver.
"""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np, torch as t, json,itertools
from pathlib import Path
R=Path(__file__).parent;t.set_num_threads(1);t.use_deterministic_algorithms(True);E=t.nn.functional.one_hot

def run():
 data=np.load(R/'logs/population.npz');meta0=json.loads((R/'results/population_design.json').read_text());select=[i for i,m in enumerate(meta0) if m['rep']==0];meta=[meta0[i] for i in select];orig=data['original'][select];X=data['state'];n=len(orig);B=64;seeds=[m['seed'] for m in meta];xx=t.tensor(X);obs=E(xx,4).float().flatten(-2).expand(n,-1,-1);parent=orig.copy();rows=[];logs={};models={};rs=[np.random.default_rng(s+900000) for s in seeds]
 def init(off):
  p=[]
  for j,(i,o) in enumerate([(12,64),(64,12)]):
   w=[];b=[]
   for s in seeds:
    g=t.Generator().manual_seed(s+off+100000*j);w.append((t.rand(i,o,generator=g)*2-1)/i**.5);b.append((t.rand(1,o,generator=g)*2-1)/i**.5)
   p.extend([t.stack(w).requires_grad_(),t.stack(b).requires_grad_()])
  return p
 def net(x,p):return ((x.bmm(p[0])+p[1]).tanh().bmm(p[2])+p[3]).reshape(n,-1,3,4)
 def one(m):return E(t.as_tensor(m),4).float().flatten(-2)
 def sample(z,g):
  q=z.softmax(-1);lp=z.log_softmax(-1);a=t.stack([t.multinomial(p.reshape(-1,4),1,generator=r).reshape(p.shape[:-1]) for p,r in zip(q.detach(),g)]);return a,lp.gather(-1,a[...,None]).squeeze(-1).sum(-1),-(q*lp).sum((-1,-2))
 for gen in range(1,4):
  train=np.stack([r.choice(64,24,replace=False) for r in rs]);held=np.stack([~np.isin(np.arange(64),a) for a in train]);pa=init(10000+gen*1000);pb=init(20000+gen*1000);ga=[t.Generator().manual_seed(s+70000+gen*1000) for s in seeds];gb=[t.Generator().manual_seed(s+80000+gen*1000) for s in seeds];raw=[]
  for phase,p in [('receiver',pb),('sender',pa)]:
   opt=t.optim.Adam(p,lr=.008)
   for step in range(450):
    ix=np.stack([r.choice(q,B) for r,q in zip(rs,train)]);y=xx[ix];ind=np.arange(n)[:,None]
    if phase=='receiver':
     m=t.tensor(parent[ind,ix]);pred,lp,en=sample(net(one(m),pb),gb)
    else:
     m,lp,en=sample(net(obs[ind,ix],pa),ga)
     with t.no_grad():pred=net(one(m),pb).argmax(-1)
    r=(pred==y).all(-1).float();adv=r-r.mean(1,keepdim=True);loss=-(adv*lp).mean(1)-.015*en.mean(1);opt.zero_grad();loss.sum().backward();opt.step();raw.append(np.concatenate([ix[...,None],m.numpy(),pred.numpy()],-1).astype('uint8'))
   if phase=='receiver':
    with t.no_grad():parentpred=net(one(parent),pb).argmax(-1).numpy()
  with t.no_grad():child=net(obs,pa).argmax(-1).numpy();selfpred=net(one(child),pb).argmax(-1).numpy();originalpred=net(one(orig),pb).argmax(-1).numpy()
  for i,m in enumerate(meta):
   h=held[i];exact=lambda p:float((p[i,h]==X[h]).all(1).mean());rows.append(dict(**m,generation=gen,parent_held=exact(parentpred),self_held=exact(selfpred),original_held=exact(originalpred),retention=float((child[i]==orig[i]).all(1).mean()),parent_agreement=float((child[i]==parent[i]).all(1).mean()),unique=len(np.unique(child[i],axis=0))))
  logs.update({f'g{gen}_{k}':v for k,v in dict(train=train,child=child,parent_prediction=parentpred,self_prediction=selfpred,original_prediction=originalpred,events=np.array(raw)).items()})
  for k,ps in [('a',pa),('b',pb)]:
   for j,v in enumerate(ps):models[f'g{gen}_{k}{j}']=v.detach().numpy()
  parent=child
  print(gen,{arm:{k:round(float(np.mean([r[k] for r in rows if r['generation']==gen and r['arm']==arm])),4) for k in ('parent_held','self_held','retention')} for arm in ['learned','shuffled']},flush=True)
 np.savez_compressed(R/'logs/turnover.npz',state=X,original=orig,**logs);np.savez_compressed(R/'models/turnover.npz',**models);(R/'results/turnover.json').write_text(json.dumps(rows,indent=2));(R/'results/turnover_design.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':run()
