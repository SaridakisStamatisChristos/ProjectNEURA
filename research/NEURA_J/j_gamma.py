"""Fresh linear policy learners: receive symbols and scalar exact reward only. Nested observation subsets; no original parameters/history."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,json
R=Path(__file__).parent;E=np.eye(4,dtype='float32');sources=[]
for p in sorted((R/'results').glob('*_factor_*.json')):
 if p.stem.startswith('control'):continue
 rows=[r for r in json.loads(p.read_text()) if r['step']==900];z=np.load(R/'logs'/f'{p.stem}_900_eval.npz');x=z['state'];good=[i for i,r in enumerate(rows) if r['perfect']];bad=sorted([i for i,r in enumerate(rows) if not r['perfect']],key=lambda i:(-rows[i]['train'],rows[i]['seed']))[:len(good)]
 for i in good+bad:
  sources.append((p.stem,rows[i]['seed'],rows[i]['perfect'],z['message'][i],z['train'][i]))
# equal numbers of positive/control codes, same source condition; 5 fresh learners per code
meta=[];msgs=[];masks=[];orders=[];rng=[]
for name,s,perfect,m,tr in sources:
 for rep in range(5):
  seed=500000+s*11+rep;rr=np.random.default_rng(seed);meta.append(dict(source=name,source_seed=s,perfect=perfect,replica=rep,seed=seed));msgs.append(m);masks.append(tr);orders.append(rr.permutation(np.flatnonzero(tr)));rng.append(rr)
M=np.stack(msgs);T=np.stack(masks);O=np.stack(orders);n=len(M);rows=[];b=32
for size in (12,24,48):
 # independently initialized learners; same nested exposure subsets, new RNG per size
 rs=[np.random.default_rng(q['seed']+size*100000) for q in meta];w=np.stack([r.normal(0,.1,(12,12)).astype('f') for r in rs]);c=np.zeros((n,1,12),'f');mw=np.zeros_like(w);vw=np.zeros_like(w);mc=np.zeros_like(c);vc=np.zeros_like(c);raw=[];allm=E[M].reshape(n,64,12)
 for step in range(1,601):
  ix=np.stack([o[r.integers(size,size=b)] for o,r in zip(O,rs)]);a=allm[np.arange(n)[:,None],ix];y=x[ix];z=(a@w+c).reshape(n,b,3,4);q=np.exp(z-z.max(-1,keepdims=True));q/=q.sum(-1,keepdims=True);u=np.stack([r.random((b,3)) for r in rs]);p=np.minimum((u[...,None]>q.cumsum(-1)).sum(-1),3);r=(p==y).all(-1).astype('f');adv=r-r.mean(1,keepdims=True);log=np.log(np.maximum(q,1e-30));g=((q-E[p])*adv[...,None,None]+.02/3*q*(log-(q*log).sum(-1,keepdims=True))).reshape(n,b,12)/b;gw=a.transpose(0,2,1)@g;gc=g.sum(1,keepdims=True)
  for v,d,mom,vel in ((w,gw,mw,vw),(c,gc,mc,vc)):
   mom[:]=.9*mom+.1*d;vel[:]=.999*vel+.001*d*d;v-=.008*mom/(1-.9**step)/(np.sqrt(vel/(1-.999**step))+1e-8)
  raw.append(np.concatenate([ix[...,None],M[np.arange(n)[:,None],ix],p,r[...,None]],-1).astype('uint8'))
 pred=(allm@w+c).reshape(n,64,3,4).argmax(-1)
 for i,q in enumerate(meta):rows.append(dict(**q,examples=size,subset=float((pred[i,O[i,:size]]==x[O[i,:size]]).all(1).mean()),test=float((pred[i,~T[i]]==x[~T[i]]).all(1).mean()),full=float((pred[i]==x).all(1).mean())))
 np.savez_compressed(R/'logs'/f'gamma_{size}.npz',state=x,train=T,subset=O[:,:size],messages=M,prediction=pred,events=np.stack(raw));np.savez_compressed(R/'models'/f'gamma_{size}.npz',weight=w,bias=c);print(size,{k:np.mean([r['test'] for r in rows if r['examples']==size and r['perfect']==k]) for k in (True,False)},flush=True)
(R/'results/gamma.json').write_text(json.dumps(rows,indent=2))
