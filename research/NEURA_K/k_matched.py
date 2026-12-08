"""Matched NumPy/PyTorch REINFORCE, common initialization, action uniforms and dataset.
Float64, compare local gradients and Adam updates at identical pre-step states.
Reference rebasing prevents accumulated rounding divergence; not free-running equivalence.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,torch as t,json,itertools
from pathlib import Path
R=Path(__file__).parent;t.set_num_threads(1);t.use_deterministic_algorithms(True);E=np.eye(4);X=np.array(list(itertools.product(range(4),repeat=3)));A=E[X].reshape(64,12);idx=np.flatnonzero(X.sum(1)%4!=0);B=64

def nf(x,p):
 h=np.tanh(x@p[0]+p[1]);z=(h@p[2]+p[3]).reshape(-1,3,4);q=np.exp(z-z.max(-1,keepdims=True));q/=q.sum(-1,keepdims=True);return h,q

def tf(x,p):return ((x@p[0]+p[1]).tanh()@p[2]+p[3]).reshape(-1,3,4)
def nchoose(q,u):return np.minimum((q.cumsum(-1)<u[...,None]).sum(-1),3)
def tchoose(z,u):return (z.softmax(-1).cumsum(-1)<t.tensor(u)[...,None]).sum(-1).clamp(max=3)
def grad(x,h,q,a,adv,ent,p):
 l=np.log(q);g=((q-E[a])*adv[:,None,None]+ent*q*(l-(q*l).sum(-1,keepdims=True)))/len(x);g=g.reshape(-1,12);dh=(g@p[2].T)*(1-h*h);return [x.T@dh,dh.sum(0),h.T@g,g.sum(0)]
def obj(x,p,act,adv,ent):
 _,q=nf(x,p);l=np.log(q);return float(-(adv[:,None]*np.take_along_axis(l,act[...,None],-1).squeeze(-1)).sum()/len(x)+ent*(q*l).sum()/len(x))
def tloss(z,a,adv,ent):
 l=z.log_softmax(-1);return -(t.tensor(adv)[:,None]*l.gather(-1,a[...,None]).squeeze(-1)).sum()/len(a)+ent*(z.softmax(-1)*l).sum()/len(a)

def run(seed):
 r=np.random.default_rng(seed);p=[]
 for i,o in [(12,64),(64,12),(12,64),(64,12)]:p.extend([r.uniform(-1/i**.5,1/i**.5,(i,o)),r.uniform(-1/i**.5,1/i**.5,o)])
 initial=[v.copy() for v in p];pt=[t.tensor(v,requires_grad=True) for v in p];opt=t.optim.Adam(pt,lr=.008);m=[np.zeros_like(v) for v in p];v=[np.zeros_like(a) for a in p];maxg=maxp=maxfd=0.;events=[];tapes=[];check=0;fdchecks=0
 for step in range(1,901):
  # Rebase the independent local oracle to identical pre-step state and moments.
  with t.no_grad():
   for i,w in enumerate(pt):
    w.copy_(t.tensor(p[i]));opt.state[w]["step"]=t.tensor(float(step-1));opt.state[w]["exp_avg"]=t.tensor(m[i]);opt.state[w]["exp_avg_sq"]=t.tensor(v[i])
  ix=r.choice(idx,B);u=r.random((2,B,3));x=A[ix];target=X[ix];h,q=nf(x,p[:4]);a=nchoose(q,u[0]);y=E[a].reshape(B,12);h2,q2=nf(y,p[4:]);b=nchoose(q2,u[1]);rew=(b==target).mean(-1);adv=rew-rew.mean();g=grad(x,h,q,a,adv,.02,p[:4])+grad(y,h2,q2,b,adv,.02/3,p[4:]);za=tf(t.tensor(x),pt[:4]);at=tchoose(za,u[0]);yb=t.nn.functional.one_hot(at,4).double().reshape(B,12);zb=tf(yb,pt[4:]);bt=tchoose(zb,u[1]);assert np.array_equal(a,at.numpy()) and np.array_equal(b,bt.numpy());rt=(bt.numpy()==target).mean(-1);ad=rt-rt.mean();opt.zero_grad();(tloss(za,at,ad,.02)+tloss(zb,bt,ad,.02/3)).backward();
  for i in range(8):
   maxg=max(maxg,float(np.max(np.abs(g[i]-pt[i].grad.numpy()))));np.testing.assert_allclose(g[i],pt[i].grad.numpy(),rtol=1e-8,atol=1e-11);check+=1
   if step in [1,450,900]:
    for _ in range(4):
     loc=tuple(r.integers(s) for s in p[i].shape);pp=p[:4] if i<4 else p[4:];j=i%4;orig=p[i][loc];e=1e-5;args=(x,a,.02) if i<4 else (y,b,.02/3);p[i][loc]=orig+e;plus=obj(args[0],pp,args[1],adv,args[2]);p[i][loc]=orig-e;minus=obj(args[0],pp,args[1],adv,args[2]);p[i][loc]=orig;err=abs((plus-minus)/(2*e)-g[i][loc]);maxfd=max(maxfd,err);assert err<1e-8;fdchecks+=1
  for i in range(8):
   m[i]=.9*m[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]**2;p[i]-=.008*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)
  opt.step()
  for i in range(8):
   maxp=max(maxp,float(np.max(np.abs(p[i]-pt[i].detach().numpy()))));np.testing.assert_allclose(p[i],pt[i].detach().numpy(),rtol=1e-8,atol=1e-11);check+=1
  events.append(np.concatenate([ix[:,None],a,b],-1).astype('uint8'));tapes.append(u)
 _,q=nf(A,p[:4]);a=q.argmax(-1);_,q=nf(E[a].reshape(64,12),p[4:]);b=q.argmax(-1);held=~np.isin(np.arange(64),idx);np.savez_compressed(R/'logs'/f'matched_{seed}.npz',state=X,events=np.array(events),uniforms=np.array(tapes),message=a,prediction=b);np.savez_compressed(R/'models'/f'matched_{seed}.npz',**{f'initial{i}':x for i,x in enumerate(initial)},**{f'numpy{i}':x for i,x in enumerate(p)},**{f'torch{i}':x.detach().numpy() for i,x in enumerate(pt)});return dict(seed=seed,mode="rebased_local_oracle",checks=check,finite_difference_checks=fdchecks,max_gradient_error=maxg,max_parameter_error=maxp,max_finite_difference_error=maxfd,test=float((b[held]==X[held]).all(1).mean()))
if __name__=='__main__':
 rows=[]
 for s in range(1601,1604):
  rows.append(run(s));print(rows[-1],flush=True)
 (R/'results/matched.json').write_text(json.dumps(rows,indent=2))
