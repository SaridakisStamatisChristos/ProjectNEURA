"""K4: equal six-bit hard forward channels (categorical vs scalar-quantized latent), BSC noise.
K2 control: fixed six 8-ary symbols, gradient-assisted graph reconstruction.
All training gradients cross channel via STE; NOT reward-only learning.
"""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,torch as t,json,itertools
from pathlib import Path
R=Path(__file__).parent;t.set_num_threads(1);t.use_deterministic_algorithms(True);E=t.nn.functional.one_hot

def run(kind,noise,graph=False):
 seeds=list(range(1401,1413)) if not graph else list(range(1001,1009));n=len(seeds);B=64;K,L=(8,6) if graph else (4,3);bits=int(np.log2(K));tag='graph_ste' if graph else f'{kind}_noise{int(noise*100)}';rs=[np.random.default_rng(s+11000) for s in seeds];gn=[np.random.default_rng(s+22000) for s in seeds]
 if graph:
  from k_graph import X,obs,base,cycle,novel,new
  tr=np.broadcast_to(base,(n,len(X)));fields=[3]*3+[2]*6;few=np.stack([r.choice(np.flatnonzero(new),24,replace=False) for r in rs]);masks={'base':base,'cycle':cycle&~novel,'new_atom':new,'new_atom_cycle':novel&cycle}
 else:
  X=np.array(list(itertools.product(range(4),repeat=3)));obs=E(t.tensor(X),4).float().flatten(-2);tr=np.broadcast_to(X.sum(1)%4!=0,(n,len(X)));fields=[4]*3
 X_t=t.tensor(X);obs=obs.expand(n,-1,-1);q=t.arange(K);levels=t.linspace(-1,1,K);width=L if kind=='latent' else L*K
 def init(dims,offset):
  p=[]
  for j,(i,o) in enumerate(zip(dims[:-1],dims[1:])):
   w=[];b=[]
   for s in seeds:
    g=t.Generator().manual_seed(s+offset+100000*j);w.append((t.rand(i,o,generator=g)*2-1)/i**.5);b.append((t.rand(1,o,generator=g)*2-1)/i**.5)
   p.extend([t.stack(w).requires_grad_(),t.stack(b).requires_grad_()])
  return p
 def net(x,p):return (x.bmm(p[0])+p[1]).tanh().bmm(p[2])+p[3]
 pa=init([obs.shape[-1],96,width],1000);pb=init([width,96,sum(fields)],2000);opt=t.optim.Adam(pa+pb,lr=.008)
 def send(x,mask):
  z=net(x,pa)
  if kind=='latent':
   soft=z.tanh();ids=((soft+1)*(K-1)/2).round().long().clamp(0,K-1);rx=ids^mask;hard=levels[rx];v=hard+(soft-soft.detach())
  else:
   soft=z.reshape(n,-1,L,K).softmax(-1);ids=soft.argmax(-1);rx=ids^mask;hard=E(rx,K).float();v=(hard+(soft-soft.detach())).flatten(-2)
  return ids,rx,v
 def recv(v):return net(v,pb).split(fields,dim=-1)
 def mask(size,rng,prob):
  return t.tensor(np.stack([sum(((r.random((size,L))<prob).astype('int64')<<b) for b in range(bits)) for r in rng]))
 logs={};models={};raw=[];rows=[];phases=[('base',1000),('adapt',350)] if graph else [('base',800)]
 for phase,steps in phases:
  for step in range(steps):
   if phase=='adapt':ix=np.stack([np.concatenate([r.choice(np.flatnonzero(base),B//2),r.choice(f,B//2)]) for r,f in zip(rs,few)])
   else:ix=np.stack([r.choice(np.flatnonzero(m),B) for r,m in zip(rs,tr)])
   y=X_t[ix];ids,rx,v=send(obs[np.arange(n)[:,None],ix],mask(B,gn,noise));z=recv(v);loss=sum(t.nn.functional.cross_entropy(a.reshape(-1,k),y[...,j].reshape(-1)) for j,(a,k) in enumerate(zip(z,fields)));opt.zero_grad();loss.backward();opt.step();pred=t.stack([a.detach().argmax(-1) for a in z],-1);raw.append(np.concatenate([ix[...,None],ids.numpy(),rx.numpy(),pred.numpy()],-1).astype('uint16'))
  with t.no_grad():
   for prob in ([0.] if graph else [0.,.01,.05,.1,.2]):
    repeats=1 if prob==0 else 128;er=[np.random.default_rng(s+90000+int(prob*1000)) for s in seeds];xx=obs.repeat(1,repeats,1);ids,rx,v=send(xx,mask(len(X)*repeats,er,prob));p=t.stack([a.argmax(-1) for a in recv(v)],-1).numpy().reshape(n,repeats,len(X),-1);ids=ids.numpy().reshape(n,repeats,len(X),L);rx=rx.numpy().reshape(ids.shape)
    for i,s in enumerate(seeds):
     row=dict(seed=s,phase=phase,eval_noise=prob);ms={'train':tr[i],'test':~tr[i]} if not graph else dict(masks, new_atom=new&~np.isin(np.arange(len(X)),few[i]))
     for key,m in ms.items():row[key]=float((p[i,:,m,:]==X[m,None,:]).all(-1).mean());row[key+'_field']=float((p[i,:,m,:]==X[m,None,:]).mean())
     counts=np.unique(ids[i,0],axis=0,return_counts=True)[1]/len(X);row['entropy']=float(-(counts*np.log2(counts)).sum());rows.append(row)
    logs[f'{phase}_{int(prob*100)}_message']=ids;logs[f'{phase}_{int(prob*100)}_received']=rx;logs[f'{phase}_{int(prob*100)}_prediction']=p
   for k,ps in [('a',pa),('b',pb)]:
    for j,v in enumerate(ps):models[f'{phase}_{k}{j}']=v.detach().numpy().copy()
  rr=[r for r in rows if r['phase']==phase and r['eval_noise']==0];print(tag,phase,{k:round(float(np.mean([r[k] for r in rr])),4) for k in (['base','cycle','new_atom','new_atom_cycle'] if graph else ['train','test','entropy'])},flush=True)
 np.savez_compressed(R/'logs'/f'{tag}.npz',state=X,train=tr,seeds=seeds,observations=obs[0].numpy(),events=np.stack(raw),**({'few':few,'cycle':cycle,'novel':novel} if graph else {}),**logs);np.savez_compressed(R/'models'/f'{tag}.npz',**models);(R/'results'/f'{tag}.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
 run('categorical',0,True)
 for kind in ['categorical','latent']:
  for noise in [0.,.05]:run(kind,noise)
