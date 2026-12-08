import itertools, json, time, platform, argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
R=Path(__file__).resolve().parent
K=4; SEEDS=[17,29,43,59,71]; STEPS=450; B=64
CONFIGS=[('A',1,1,'discrete'),('A_reward',1,1,'reward'),('B',2,2,'discrete'),('C',3,3,'discrete'),('D2',3,2,'discrete'),('D1',3,1,'discrete'),('D4',3,4,'discrete'),('G_quant',3,3,'quant'),('G_float',3,3,'float'),('C_opaque',3,3,'opaque'),('C_reward',3,3,'reward')]
def grid(d):return np.array(list(itertools.product(range(K),repeat=d)))
class Alpha(nn.Module):
 def __init__(self,d,l,mode):
  super().__init__();self.d=d;self.l=l;self.mode=mode;self.net=nn.Sequential(nn.Linear(K**d if mode=='opaque' else d*K,64),nn.Tanh(),nn.Linear(64,l if mode in ('quant','float') else l*K))
 def forward(self,x,train=False):
  v=F.one_hot((x*torch.tensor([K**i for i in range(self.d)])).sum(1),K**self.d).float() if self.mode=='opaque' else F.one_hot(x,K).float().flatten(1)
  z=self.net(v)
  if self.mode in ('quant','float'):
   v=z.sigmoid()
   if self.mode=='float':return v,v,None
   ids=(v*(K-1)).round().long();return ids.float()/(K-1)+(v-v.detach()),ids,None
  z=z.reshape(-1,self.l,K)
  if self.mode=='reward':
   dist=torch.distributions.Categorical(logits=z);ids=dist.sample() if train else z.argmax(-1);return F.one_hot(ids,K).float().flatten(1),ids,(dist.log_prob(ids).sum(1),dist.entropy().sum(1))
  soft=F.gumbel_softmax(z,tau=1.,hard=False) if train else z.softmax(-1);ids=soft.argmax(-1);hard=F.one_hot(ids,K).float();v=hard+(soft-soft.detach()) if train else hard;return v.flatten(1),ids,None
class Beta(nn.Module):
 def __init__(self,d,l,mode):
  super().__init__();self.d=d;self.net=nn.Sequential(nn.Linear(l if mode in ('quant','float') else l*K,64),nn.Tanh(),nn.Linear(64,d*K))
 def forward(self,m):return self.net(m).reshape(-1,self.d,K)
def channel(m,mode):
 t=torch.as_tensor(m)
 return t.float() if mode=='float' else t.float()/(K-1) if mode=='quant' else F.one_hot(t.long(),K).float().flatten(1)
def ce(out,y):return F.cross_entropy(out.flatten(0,1),y.flatten())
def acc(x,p):return float(np.all(x==p,axis=1).mean()) if len(x) else None
def entropy(x):
 x=np.asarray(x).reshape(len(x),-1);_,c=np.unique(x,axis=0,return_counts=True);p=c/c.sum();return float(-(p*np.log2(p)).sum())
def mi(x,y):return entropy(x)+entropy(y)-entropy(np.column_stack((x,y)))
def topo(x,m,mode):
 a=pdist(x,'hamming');b=pdist(m,'euclidean' if mode=='float' else 'hamming');return float(spearmanr(a,b).statistic) if np.ptp(a) and np.ptp(b) else None
def pred(beta,m,mode):
 with torch.no_grad():return beta(channel(m,mode)).argmax(-1).numpy()
def run(name,d,l,mode,seed,steps,initial=None,split_mode="modular"):
 torch.manual_seed(seed);rng=np.random.default_rng(seed+10000);x=grid(d);tr=np.ones(len(x),bool) if d<3 else x.sum(1)%4!=0;
 if split_mode=="random16":
  tr=np.ones(len(x),bool);tr[np.random.default_rng(seed+90000).permutation(len(x))[:16]]=False
 test=~tr;t=torch.tensor(x[tr]);a=Alpha(d,l,mode);b=Beta(d,l,mode);oa=torch.optim.Adam(a.parameters(),lr=.008);ob=torch.optim.Adam(b.parameters(),lr=.008);hist=[];lx=[];lm=[];lp=[];lr=[]
 if initial:
  old=torch.load(R/'models'/f'{initial}_{seed}.pt',weights_only=True);aw=old['alpha'];bw=old['beta'];aw['net.2.weight']=aw['net.2.weight'][:l*K];aw['net.2.bias']=aw['net.2.bias'][:l*K];bw['net.0.weight']=bw['net.0.weight'][:,:l*K];a.load_state_dict(aw);b.load_state_dict(bw)
 for i in range(steps):
  y=t[torch.tensor(rng.integers(len(t),size=B))];msg,ids,extra=a(y,True);assert torch.equal(msg.detach(),channel(ids.detach(),mode)), "noncanonical channel";out=b(msg);p=out.argmax(-1);r=(p==y).float().mean(1);oa.zero_grad();ob.zero_grad()
  if mode=='reward':
   dist=torch.distributions.Categorical(logits=out);p=dist.sample();r=(p==y).float().mean(1);adv=(r-r.mean()).detach();loss=-(adv*(extra[0]+dist.log_prob(p).sum(1))).mean()-.02*(extra[1].mean()+dist.entropy().mean())
  else:loss=ce(out,y)
  loss.backward();oa.step();ob.step();lx.append(y.numpy().astype('uint8'));lm.append(ids.detach().numpy().astype('float32' if mode=='float' else 'uint8'));lp.append(p.detach().numpy().astype('uint8'));lr.append(r.detach().numpy().astype('float32'))
  if i%50==0 or i==steps-1:hist.append([i,float(loss.detach()),float(r.mean())])
 with torch.no_grad():_,m,_=a(torch.tensor(x));m=m.numpy()
 p=pred(b,m,mode);rec=dict(name=name,seed=seed,d=d,length=l,mode=mode,train_accuracy=acc(x[tr],p[tr]),test_accuracy=acc(x[test],p[test]),full_accuracy=acc(x,p),attribute_accuracy=float((x==p).mean()),history=hist,n_train=int(tr.sum()),n_test=int(test.sum()),entropy_bits=entropy(m),mi_bits=mi(x,m),unique_messages=len(np.unique(m,axis=0)),capacity_bits=l*(32 if mode=='float' else 2),topsim=topo(x,m,mode),position_mi=[[mi(m[:,j],x[:,k]) for k in range(d)] for j in range(l)])
 rec['warm_start']=initial;rec['split_mode']=split_mode;rec['channel_exact_checked_steps']=steps;rec['semantic_consistency']=None if mode=='float' else float(np.mean(np.max(rec['position_mi'],axis=1))/2);rec['information_efficiency']=rec['mi_bits']/rec['capacity_bits'];rec['test_predicate_accuracy']=float(((p[test,0]==p[test,1])==(x[test,0]==x[test,1])).mean()) if d>1 and test.any() else None
 ev={};co={}
 def assess(label,msg):
  pr=pred(b,msg,mode);ev[label+'_message']=msg;ev[label+'_prediction']=pr;co[label]={'full':acc(x,pr),'test':acc(x[test],pr[test])}
 for j in range(10):
  assess(f'random_{j}',rng.random(m.shape).astype('float32') if mode=='float' else rng.integers(K,size=m.shape));assess(f'permutation_{j}',m[rng.permutation(len(m))]);noisy=m.copy()
  if mode=='float':noisy=np.clip(m+rng.normal(0,.1,m.shape),0,1).astype('float32')
  else:
   mask=rng.random(m.shape)<.1;noisy[mask]=(noisy[mask]+rng.integers(1,K,size=mask.sum()))%K
  assess(f'noise_{j}',noisy)
 assess('no_communication',np.zeros_like(m));assess('reverse',m[:,::-1].copy())
 if mode!='float':assess('substitution',(m+1)%K)
 for j in range(l):
  erased=m.copy();erased[:,j]=0;assess(f'ablate_{j}',erased)
 fixed=np.zeros_like(x);fixed[:,:min(l,d)]=x[:,:min(l,d)];rec.update(fixed_baseline_full=acc(x,fixed),fixed_baseline_test=acc(x[test],fixed[test]),uniform_capacity_bound=min(1.,K**l/len(x)) if mode!='float' else None,controls=co)
 np.savez_compressed(R/'logs'/f'{name}_{seed}_train.npz',state=lx,message=lm,prediction=lp,reward=lr);np.savez_compressed(R/'logs'/f'{name}_{seed}_eval.npz',state=x,train_mask=tr,message=m,prediction=p,fixed_prediction=fixed,**ev);torch.save(dict(alpha=a.state_dict(),beta=b.state_dict(),config=(d,l,mode)),R/'models'/f'{name}_{seed}.pt')
 if name=='C':
  rec['gamma']={}
  for n in (12,24,48):
   torch.manual_seed(seed+500+n);g=Beta(d,l,mode);opt=torch.optim.Adam(g.parameters(),lr=.008);subset=rng.permutation(np.where(tr)[0])[:n];gm=channel(m[subset],mode);gy=torch.tensor(x[subset]);gl=[]
   for i in range(300):
    out=g(gm);loss=ce(out,gy);gl.append(out.argmax(-1).detach().numpy().astype('uint8'));opt.zero_grad();loss.backward();opt.step()
   gp=pred(g,m,mode);rec['gamma'][str(n)]=dict(training_subset_accuracy=acc(x[subset],gp[subset]),original_train_accuracy=acc(x[tr],gp[tr]),test_accuracy=acc(x[test],gp[test]));torch.save(g.state_dict(),R/'models'/f'Gamma_{seed}_{n}.pt');np.savez_compressed(R/'logs'/f'Gamma_{seed}_{n}.npz',subset=subset,state=x[subset],message=m[subset],predictions=gl,eval_prediction=gp)
 return rec
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--seeds',type=int,nargs='+',default=SEEDS);ap.add_argument('--only',nargs='+');args=ap.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);start=time.time();records=[]
 for name,d,l,mode in CONFIGS:
  if args.only and name not in args.only:continue
  for seed in args.seeds:
   r=run(name,d,l,mode,seed,args.steps);records.append(r);print(name,seed,r['train_accuracy'],r['test_accuracy'],flush=True);(R/'results'/'runs.json').write_text(json.dumps(records,indent=2,allow_nan=False))
 if not args.only:
  for name,l,initial in [('D_anneal3',3,'D4'),('D_anneal2',2,'D_anneal3'),('D_anneal1',1,'D_anneal2')]:
   for seed in args.seeds:
    r=run(name,3,l,'discrete',seed,args.steps,initial);records.append(r);print(name,seed,r['train_accuracy'],r['test_accuracy'],flush=True);(R/'results'/'runs.json').write_text(json.dumps(records,indent=2,allow_nan=False))
 (R/'results'/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),platform=platform.platform(),numpy=np.__version__,torch=torch.__version__,steps=args.steps,batch=B,seeds=args.seeds,wall_seconds=time.time()-start,cpu_threads=1),indent=2))
