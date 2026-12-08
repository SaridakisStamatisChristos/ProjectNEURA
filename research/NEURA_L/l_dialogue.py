import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import itertools,json,numpy as np,torch as t
from pathlib import Path
R=Path(__file__).parent;t.set_num_threads(1);t.use_deterministic_algorithms(True);E=t.nn.functional.one_hot
X=np.array(list(itertools.product(range(4),repeat=3)));tr=X.sum(1)%4!=0;obs=E(t.tensor(X),4).float().flatten(-2);Y=t.tensor(X);seeds=list(range(2101,2113));N=len(seeds);steps=600

def init(shape,offset):return t.stack([(t.rand(*shape,generator=t.Generator().manual_seed(s+offset))*2-1)*.15 for s in seeds]).requires_grad_()
def net(x,p):return (x.bmm(p[0])+p[1]).tanh().bmm(p[2])+p[3]
def mlp(d,o,off):return [init((d,48),off),init((1,48),off+1),init((48,o),off+2),init((1,o),off+3)]
def entropy(p):return -(p*p.clamp_min(1e-12).log()).sum(-1)
def run(mode,sampled=False):
 tag=mode+("_reward" if sampled else "")
 if mode in ('oneway16','oneway4'): A=16 if mode=='oneway16' else 4; Q=1; two=False
 elif mode=='two_binary': Q=A=2;two=True
 else:Q=A=4;two=False
 paths=np.array(list(itertools.product(range(Q),range(A),range(Q),range(A)))) if two else np.array(list(itertools.product(range(Q),range(A))))
 P=len(paths);q1,a1=paths[:,:2].T; q2,a2=paths[:,2:].T if two else (None,None)
 pa=mlp(12+Q,A,1000); pq=init((3,Q),2000);pb=init((3,P,4),3000);par=pa+[pb]
 if mode not in ('fixed','frozen','oneway16','oneway4'):par+=[pq]
 if two:pq2=init((3,Q,A,Q),4000);pa2=mlp(12+2*Q+A,A,5000);par+=[pq2]+pa2
 if mode=='fixed':fixed=t.tensor(np.stack([np.eye(Q)[np.random.default_rng(s).permutation(Q)[:3]] for s in seeds]),dtype=t.float32)
 def probs(idx):
  S=len(idx);q=fixed if mode=='fixed' else pq.softmax(-1)
  u=obs[idx][None,:,None,:].expand(N,S,Q,12);v=t.eye(Q)[None,None].expand(N,S,Q,Q)
  a=net(t.cat([u,v],-1).reshape(N,S*Q,-1),pa).reshape(N,S,Q,A).softmax(-1)
  p=q[:,None,:,q1]*a[:,:,q1,a1][:,:,None,:]
  if two:
   hist=t.tensor(list(itertools.product(range(Q),range(A),range(Q))));h=t.cat([E(hist[:,0],Q),E(hist[:,1],A),E(hist[:,2],Q)],-1).float();H=len(h)
   u=obs[idx][None,:,None,:].expand(N,S,H,12);v=h[None,None].expand(N,S,H,h.shape[-1]);a_second=net(t.cat([u,v],-1).reshape(N,S*H,-1),pa2).reshape(N,S,Q,A,Q,A).softmax(-1)
   p=p*pq2.softmax(-1)[:,None,:,q1,a1,q2]*a_second[:,:,q1,a1,q2,a2][:,:,None,:]
  b=pb.softmax(-1);correct=b[:,None].expand(N,S,3,P,4).gather(-1,Y[idx][None,:,:,None,None].expand(N,S,3,P,1)).squeeze(-1)
  return p,b,correct
 idx=np.flatnonzero(tr);opt=t.optim.Adam(par,lr=.025);trace=[];trainpath=[];trainreceiver=[];events=[];gs=[t.Generator().manual_seed(s+123456) for s in seeds]
 for step in range(steps):
  p,b,c=probs(idx);score=(p*c).sum(-1).mean((1,2))
  if sampled:
   path=t.stack([t.multinomial(p[i].detach().reshape(-1,P),1,generator=g).reshape(len(idx),3) for i,g in enumerate(gs)]);bp=b[:,None].expand(N,len(idx),3,P,4).gather(3,path[...,None,None].expand(N,len(idx),3,1,4)).squeeze(3);act=t.stack([t.multinomial(bp[i].detach().reshape(-1,4),1,generator=g).reshape(len(idx),3) for i,g in enumerate(gs)]);rew=(act==Y[idx]).float();adv=rew-rew.mean((1,2),keepdim=True);logp=p.gather(-1,path[...,None]).squeeze(-1).clamp_min(1e-12).log()+bp.gather(-1,act[...,None]).squeeze(-1).clamp_min(1e-12).log();loss=-((adv*logp).mean((1,2))+.002*entropy(p).mean((1,2))+.002*entropy(b).mean((1,2))).sum();events.append(np.stack([path.numpy(),act.numpy()],-1).astype('uint8'))
  else:loss=-(score+.002*entropy(p).mean((1,2))+.002*entropy(b).mean((1,2))).sum()
  opt.zero_grad();loss.backward();opt.step();trace.append(score.detach().numpy());trainpath.append(p.detach().numpy().astype('float16'));trainreceiver.append(b.detach().numpy().astype('float16'))
 with t.no_grad():
  p,b,c=probs(np.arange(64));pn=p.numpy();bn=b.numpy();selected=np.empty((N,64,3),int)
  for i,s,j in itertools.product(range(N),range(64),range(3)):
   avail=np.arange(P)
   for col in range(paths.shape[1]):
    vals=paths[avail,col];w=np.bincount(vals,weights=pn[i,s,j,avail],minlength=int(paths[:,col].max()+1));avail=avail[vals==w.argmax()]
   selected[i,s,j]=avail[0]
  pred=np.take_along_axis(np.broadcast_to(bn.argmax(-1)[:,None,:,:],(N,64,3,P)),selected[...,None],axis=-1).squeeze(-1)
  fit=pred==X;exp=(p*c).sum(-1).numpy();rows=[dict(seed=s,train=float(fit[i,tr].mean()),test=float(fit[i,~tr].mean()),expected_test=float(exp[i,~tr].mean()),question_tokens=paths[selected[i,0],0].tolist()) for i,s in enumerate(seeds)]
 np.savez_compressed(R/'logs'/f'dialogue_{tag}.npz',states=X,train=tr,seeds=seeds,paths=paths,path_prob=pn,receiver_prob=bn,selected=selected,pred=pred,trace=np.array(trace),train_path=np.array(trainpath),train_receiver=np.array(trainreceiver),events=np.array(events));np.savez_compressed(R/'models'/f'dialogue_{tag}.npz',**{f'p{i}':v.detach().numpy() for i,v in enumerate(par)},query=pq.detach().numpy(),**({'fixed_query':fixed.numpy()} if mode=='fixed' else {}));(R/'results'/f'dialogue_{tag}.json').write_text(json.dumps(rows,indent=2));print(tag, np.mean([r['train'] for r in rows]),np.mean([r['test'] for r in rows]),np.mean([r['expected_test'] for r in rows]),flush=True)
if __name__=='__main__':
 for mode in ('oneway4','oneway16','learned','fixed','frozen','two_binary'):run(mode)
