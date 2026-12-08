"""Three-node graph signaling game, reward-only, autoregressive, explicit EOS."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,torch as t,itertools,json,sys
from pathlib import Path
R=Path(__file__).parent;t.set_num_threads(1);t.use_deterministic_algorithms(True);E=t.nn.functional.one_hot
X=np.array(list(itertools.product(*([range(3)]*3+[range(2)]*6))));xt=t.tensor(X);obs=t.cat([E(xt[:,:3],3).float().flatten(1),xt[:,3:].float()],1)
# edge order 01 02 10 12 20 21; heldout all directed 3-cycles
cycle=((X[:,3]&X[:,6]&X[:,7])|(X[:,4]&X[:,5]&X[:,8])).astype(bool);novel=(X[:,:3]==2).any(1);base=~cycle&~novel;new=novel&~cycle
seeds=list(range(1001,1009));n=len(seeds);B=64;L=6;K=9;H=48

def init(dims,offset):
 p=[]
 for j,(i,o) in enumerate(dims):
  ws=[];bs=[]
  for s in seeds:
   g=t.Generator().manual_seed(s+offset+100000*j);ws.append((t.rand(i,o,generator=g)*2-1)/i**.5);bs.append((t.rand(1,o,generator=g)*2-1)/i**.5)
  p += [t.stack(ws).requires_grad_(),t.stack(bs).requires_grad_()]
 return p

def sample(z,gs,training):
 q=z.softmax(-1);lp=z.log_softmax(-1);a=t.stack([t.multinomial(p.reshape(-1,p.shape[-1]),1,generator=g).reshape(p.shape[:-1]) for p,g in zip(q.detach(),gs)]) if training else z.argmax(-1)
 return a,lp.gather(-1,a[...,None]).squeeze(-1),-(q*lp).sum(-1)

def sender(v,p,gs,training):
 h=(v.bmm(p[0])+p[1]).tanh();alive=t.ones(h.shape[:2],dtype=t.bool);msgs=[];lp=t.zeros_like(alive,dtype=t.float32);en=lp.clone();ln=lp.clone()
 for j in range(L):
  a,l,e=sample(h.bmm(p[4])+p[5],gs,training);a=t.where(alive,a,K-1);lp=lp+l*alive;en=en+e*alive;ln=ln+alive;alive=alive&(a!=K-1);msgs.append(a);h=(t.cat([h,E(a,K).float()],-1).bmm(p[2])+p[3]).tanh()
 return t.stack(msgs,-1),lp,en,ln # wire symbols include first EOS

def receiver(m,p,gs,training):
 v=E(m,K).float().flatten(-2);z=(v.bmm(p[0])+p[1]).tanh().bmm(p[2])+p[3];a,l,e=sample(z[...,:9].reshape(n,m.shape[1],3,3),gs,training);b,ll,ee=sample(z[...,9:].reshape(n,m.shape[1],6,2),gs,training);return t.cat([a,b],-1),l.sum(-1)+ll.sum(-1),(e.sum(-1)+ee.sum(-1))/9

def run(cost):
 tag=f'graph_cost{int(cost*100)}';pa=init([(15,H),(H+K,H),(H,K)],10000);pb=init([(L*K,96),(96,21)],20000);opt=t.optim.Adam(pa+pb,lr=.006);rs=[np.random.default_rng(s+30000) for s in seeds];ga=[t.Generator().manual_seed(s+40000) for s in seeds];gb=[t.Generator().manual_seed(s+50000) for s in seeds];raw=[];few=np.stack([r.choice(np.flatnonzero(new),24,replace=False) for r in rs]);rows=[]
 for phase,steps in [('base',800),('adapt',250)]:
  for step in range(steps):
   if phase=='base':ix=np.stack([r.choice(np.flatnonzero(base),B) for r in rs])
   else:ix=np.stack([np.concatenate([r.choice(np.flatnonzero(base),B//2),r.choice(f,B//2)]) for r,f in zip(rs,few)])
   y=xt[ix];m,la,ea,ln=sender(obs[ix],pa,ga,True);p,lb,eb=receiver(m,pb,gb,True);r=(p==y).float().mean(-1);ra=r-cost*ln;adv=ra-ra.mean(1,keepdim=True);ad=r-r.mean(1,keepdim=True);loss=-(adv*la+ad*lb).mean(1)-.015*(ea.mean(1)+eb.mean(1));opt.zero_grad();loss.sum().backward();opt.step();raw.append(np.concatenate([ix[...,None],m.numpy(),p.numpy()],-1).astype('uint16'))
  with t.no_grad():
   m,_,_,ln=sender(obs.expand(n,-1,-1),pa,ga,False);p,_,_=receiver(m,pb,gb,False);m=m.numpy();p=p.numpy();ln=ln.numpy()
   for i,s in enumerate(seeds):
    z={'seed':s,'phase':phase,'mean_wire_symbols':float(ln[i].mean()),'distinct':len(np.unique(m[i],axis=0))};fmask=np.isin(np.arange(len(X)),few[i]);masks={'base':base,'cycle':cycle&~novel,'new_atom':new&~fmask,'new_atom_cycle':novel&cycle,'fewshot':fmask}
    for key,mask in masks.items():z[key]=float((p[i,mask]==X[mask]).all(1).mean());z[key+'_field']=float((p[i,mask]==X[mask]).mean())
    counts=np.unique(m[i],axis=0,return_counts=True)[1]/len(X);z['message_entropy']=float(-(counts*np.log2(counts)).sum());rows.append(z)
   np.savez_compressed(R/'logs'/f'{tag}_{phase}.npz',state=X,observations=obs.numpy(),base=base,cycle=cycle,novel=novel,few=few,message=m,prediction=p,length=ln,seeds=seeds);np.savez_compressed(R/'models'/f'{tag}_{phase}.npz',**{f'{k}{j}':v.detach().numpy() for k,ps in [('a',pa),('b',pb)] for j,v in enumerate(ps)})
  print(tag,phase,{k:round(float(np.mean([r[k] for r in rows if r['phase']==phase])),4) for k in ('base','cycle','new_atom','new_atom_cycle','new_atom_field','mean_wire_symbols')},flush=True)
 np.savez_compressed(R/'logs'/f'{tag}_train.npz',events=np.stack(raw),seeds=seeds);(R/'results'/f'{tag}.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
 for cost in map(float,sys.argv[1:] or ['0','.03']):run(cost)
