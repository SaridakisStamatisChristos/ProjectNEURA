"""Independent NumPy-only REINFORCE and Adam; no import of primary trainer."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np, itertools, json, time
from pathlib import Path
R=Path(__file__).parent; X=np.array(list(itertools.product(range(4),repeat=3))); tr=X.sum(1)%4!=0; idx=np.flatnonzero(tr); seeds=list(range(301,331)); n=len(seeds); b=64
E=np.eye(4,dtype=np.float32); A=E[X].reshape(64,12)
def init():
 p=[]
 for i,o in [(12,64),(64,12),(12,64),(64,12)]:
  p += [np.stack([r.uniform(-1/i**.5,1/i**.5,(i,o)).astype('f') for r in rng]),np.stack([r.uniform(-1/i**.5,1/i**.5,(1,o)).astype('f') for r in rng])]
 return p
def forward(a,p):
 h=np.tanh(a@p[0]+p[1]);return h,(h@p[2]+p[3]).reshape(n,-1,3,4)
def sample(z,rs):
 q=np.exp(z-z.max(-1,keepdims=True));q/=q.sum(-1,keepdims=True);u=np.stack([r.random(q.shape[1:-1]) for r in rs]);s=np.minimum((u[...,None]>q.cumsum(-1)).sum(-1),3);return q,s
def gradient(a,h,q,s,adv,entropy):
 logq=np.log(np.maximum(q,1e-30));g=((q-E[s])*adv[...,None,None]+entropy*q*(logq-(q*logq).sum(-1,keepdims=True)))/b;g=g.reshape(n,b,12);dh=(g@p_local[2].transpose(0,2,1))*(1-h*h);return [a.transpose(0,2,1)@dh,dh.sum(1,keepdims=True),h.transpose(0,2,1)@g,g.sum(1,keepdims=True)]
def perfect(m,p):
 if not np.array_equal(p,X):return False
 for perm in itertools.permutations(range(3)):
  if all(all(len(set(m[X[:,k]==v,j]))==1 for v in range(4)) and len(set(m[:,j]))==4 for j,k in enumerate(perm)):return True
 return False
if __name__=='__main__':
 start=time.time();rng=[np.random.default_rng(s) for s in seeds];p=init();v=[np.zeros_like(x) for x in p];u=[np.zeros_like(x) for x in p];rsA=[np.random.default_rng(s+1000) for s in seeds];rsB=[np.random.default_rng(s+2000) for s in seeds];raw=[];rows=[]
 for step in range(1,901):
  ix=np.stack([r.choice(idx,b) for r in rng]);y=X[ix];a=A[ix];h,z=forward(a,p[:4]);q,m=sample(z,rsA);bm=E[m].reshape(n,b,12);h2,z2=forward(bm,p[4:]);q2,pred=sample(z2,rsB);reward=(pred==y).mean(-1).astype('f');adv=reward-reward.mean(1,keepdims=True);p_local=p[:4];g=gradient(a,h,q,m,adv,.02);p_local=p[4:];g+=gradient(bm,h2,q2,pred,adv,.02/3)
  for i in range(8):
   u[i]=.9*u[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]**2;p[i]-=.008*(u[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)
  raw.append(np.concatenate([ix[...,None],m,pred],-1).astype('uint8'))
  if step in (450,900):
   _,z=forward(np.broadcast_to(A,(n,64,12)),p[:4]);m=z.argmax(-1);_,z2=forward(E[m].reshape(n,64,12),p[4:]);pred=z2.argmax(-1)
   for i,s in enumerate(seeds):rows.append(dict(seed=s,step=step,train=float((pred[i,tr]==X[tr]).all(1).mean()),test=float((pred[i,~tr]==X[~tr]).all(1).mean()),full=float((pred[i]==X).all(1).mean()),perfect=perfect(m[i],pred[i])))
   np.savez_compressed(R/'logs'/f'numpy_{step}_eval.npz',state=X,train=np.broadcast_to(tr,(n,64)),message=m,prediction=pred,seeds=seeds);np.savez_compressed(R/'models'/f'numpy_{step}.npz',**{f'{k}{j}':p[j+(0 if k=='a' else 4)] for k in 'ab' for j in range(4)});print('numpy',step,np.mean([r['test'] for r in rows if r['step']==step]),sum(r['perfect'] for r in rows if r['step']==step),flush=True)
 np.savez_compressed(R/'logs/numpy_train.npz',events=np.stack(raw),seeds=seeds);(R/'results/numpy.json').write_text(json.dumps(rows,indent=2));print(time.time()-start)
