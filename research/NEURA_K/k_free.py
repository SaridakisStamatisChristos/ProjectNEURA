"""Free-running independent training from K1's fixed tapes, no per-step rebasing.
Records divergence rather than silently relaxing acceptance criteria.
"""
from k_matched import *

def run(seed):
 d=np.load(R/'logs'/f'matched_{seed}.npz');md=np.load(R/'models'/f'matched_{seed}.npz');p=[md[f'initial{i}'].copy() for i in range(8)];pt=[t.tensor(v,requires_grad=True) for v in p];opt=t.optim.Adam(pt,lr=.008);m=[np.zeros_like(v) for v in p];v=[np.zeros_like(a) for a in p];trace=[];events=[];first=None;first_tol=None
 for step,(row,u) in enumerate(zip(d['events'],d['uniforms']),1):
  ix=row[:,0].astype(int);x=A[ix];target=X[ix];h,q=nf(x,p[:4]);a=nchoose(q,u[0]);y=E[a].reshape(B,12);h2,q2=nf(y,p[4:]);b=nchoose(q2,u[1]);rew=(b==target).mean(-1);adv=rew-rew.mean();g=grad(x,h,q,a,adv,.02,p[:4])+grad(y,h2,q2,b,adv,.02/3,p[4:]);za=tf(t.tensor(x),pt[:4]);at=tchoose(za,u[0]);yb=t.nn.functional.one_hot(at,4).double().reshape(B,12);zb=tf(yb,pt[4:]);bt=tchoose(zb,u[1]);rt=(bt.numpy()==target).mean(-1);ad=rt-rt.mean();opt.zero_grad();(tloss(za,at,ad,.02)+tloss(zb,bt,ad,.02/3)).backward();
  if first is None and (not np.array_equal(a,at.numpy()) or not np.array_equal(b,bt.numpy())):first=step
  ge=max(float(np.max(np.abs(g[i]-pt[i].grad.numpy()))) for i in range(8))
  for i in range(8):
   m[i]=.9*m[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]**2;p[i]-=.008*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)
  opt.step();pe=max(float(np.max(np.abs(p[i]-pt[i].detach().numpy()))) for i in range(8));
  if first_tol is None and pe>1e-9:first_tol=step
  trace.append([step,ge,pe,float((a==at.numpy()).mean()),float((b==bt.numpy()).mean())]);events.append(np.concatenate([ix[:,None],a,b,at.numpy(),bt.numpy()],-1).astype('uint8'))
 _,q=nf(A,p[:4]);a=q.argmax(-1);_,q=nf(E[a].reshape(64,12),p[4:]);b=q.argmax(-1);at=tf(t.tensor(A),pt[:4]).argmax(-1);bt=tf(t.nn.functional.one_hot(at,4).double().reshape(64,12),pt[4:]).argmax(-1).numpy();at=at.numpy();held=~np.isin(np.arange(64),idx);np.savez_compressed(R/'logs'/f'free_{seed}.npz',trace=np.array(trace),events=np.array(events),state=X,numpy_message=a,numpy_prediction=b,torch_message=at,torch_prediction=bt);np.savez_compressed(R/'models'/f'free_{seed}.npz',**{f'numpy{i}':x for i,x in enumerate(p)},**{f'torch{i}':x.detach().numpy() for i,x in enumerate(pt)});return dict(seed=seed,first_parameter_tolerance_exceeded=first_tol,first_action_divergence=first,final_parameter_max_error=trace[-1][2],numpy_test=float((b[held]==X[held]).all(1).mean()),torch_test=float((bt[held]==X[held]).all(1).mean()),numpy_matches_rebased=bool(np.array_equal(d['message'],a) and np.array_equal(d['prediction'],b)))
if __name__=='__main__':
 rows=[]
 for s in range(1601,1604):rows.append(run(s));print(rows[-1],flush=True)
 (R/'results/free.json').write_text(json.dumps(rows,indent=2))
