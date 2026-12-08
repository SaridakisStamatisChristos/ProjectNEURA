"""Independent evaluation path; no imports from training code. Exhaustive code checks."""
from pathlib import Path
from collections import Counter
from itertools import permutations
import json, math, numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
R=Path(__file__).parent;checks=0;fail=[];details=[]
def check(ok,label):
 global checks;checks+=1
 if not ok:fail.append(label)
def f(x,p,k,i):return (np.tanh(x@p[f'{k}0'][i]+p[f'{k}1'][i])@p[f'{k}2'][i]+p[f'{k}3'][i]).reshape(-1,3,4).argmax(-1)
def oh(x):return np.eye(4,dtype=np.float32)[x].reshape(-1,12)
def exact(x,p):return float((x==p).all(-1).mean())
def ent(m):return -sum((v/len(m))*math.log2(v/len(m)) for v in Counter(map(tuple,m)).values())
def fact(x,m,p):
 if not np.array_equal(x,p):return None
 for perm in permutations(range(3)):
  if all(len(set(zip(x[:,k],m[:,j])))==4 and len(set(m[:,j]))==4 for j,k in enumerate(perm)):return perm
 return None
for path in sorted((R/'logs').glob('*_eval.npz')):
 name=path.stem[:-5];condition,step=name.rsplit('_',1);z=np.load(path);w=np.load(R/'models'/f'{name}.npz');x=z['state'];t=z['train'];rows=[r for r in json.loads((R/'results'/f'{condition}.json').read_text()) if r['step']==int(step)];rng=np.random.default_rng(5500)
 for i,s in enumerate(z['seeds']):
  m=f(np.eye(64,dtype=np.float32) if '_opaque_' in condition else oh(x),w,'a',i);p=f(oh(m),w,'b',i);label=f'{name}:{s}';tr=t[i];r=rows[i];check(int(s)==r['seed'],label+' seed');check(np.array_equal(m,z['message'][i]),label+' message');check(np.array_equal(p,z['prediction'][i]),label+' prediction');check(tr.sum()==48,label+' split size');check(all(len(set(x[tr,k]))==4 for k in range(3)),label+' train coverage');check(exact(x[tr],p[tr])==r['train'],label+' train');check(exact(x[~tr],p[~tr])==r['test'],label+' test');check(exact(x,p)==r['full'],label+' full');perm=fact(x,m,p);check(bool(perm is not None)==r['perfect'],label+' factor');
  if int(step)==900:
   h=ent(m);a=pdist(x,'hamming');b=pdist(m,'hamming');ts=float(spearmanr(a,b).statistic) if np.ptp(b) else None
   noisy=m.copy();mask=rng.random(m.shape)<.1;noisy[mask]=(noisy[mask]+rng.integers(1,4,mask.sum()))%4
   out=dict(condition=condition,seed=int(s),entropy_bits=h,mi_bits=h,efficiency=h/6,topsim=ts,random=exact(x,f(oh(rng.integers(4,size=m.shape)),w,'b',i)),permuted=exact(x,f(oh(m[rng.permutation(64)]),w,'b',i)),reverse=exact(x,f(oh(m[:,::-1]),w,'b',i)),noise=exact(x,f(oh(noisy),w,'b',i)),constant=exact(x,f(oh(np.zeros_like(m)),w,'b',i)),perfect=perm is not None)
   if perm is not None:
    # all 4096 ordered state pairs per slot; swap a token from donor; expect only mapped attribute to change
    base=np.repeat(m,64,axis=0);donor=np.tile(m,(64,1));target=np.repeat(x,64,axis=0);donorx=np.tile(x,(64,1));scores=[]
    for j,k in enumerate(perm):
     hybrid=base.copy();hybrid[:,j]=donor[:,j];y=target.copy();y[:,k]=donorx[:,k];v=exact(y,f(oh(hybrid),w,'b',i));scores.append(v);check(v==1,label+' intervention')
    out.update(perm=perm,swap_accuracy=scores,swap_cases=3*4096)
   details.append(out)
 trainfile=R/'logs'/f'{condition}_train.npz';ev=np.load(trainfile)['events'];check(ev.shape==(900,30,64,7),condition+' event shape');check(np.all(ev[...,1:]<4),condition+' symbols');check(all(np.all(t[i,ev[:,i,:,0]]) for i in range(len(t))),condition+' no test observations')
for mode in ('fixed','random','constant'):
 z=np.load(R/'logs'/f'control_{mode}.npz');w=np.load(R/'models'/f'control_{mode}.npz');rows=json.loads((R/'results'/f'control_{mode}.json').read_text());x=z['state'];tr=z['train'];ev=z['events'];check(np.all(tr[ev[...,0]]),mode+' no test observations');check(np.all(ev[...,1:]<4),mode+' range');
 if mode=='fixed':check(np.array_equal(x[ev[...,0]],ev[...,1:4]),mode+' fixed mapping')
 if mode=='constant':check(np.all(ev[...,1:4]==0),mode+' constant')
 for i,r in enumerate(rows):
  p=f(oh(z['message'][i]),w,'b',i);check(np.array_equal(p,z['prediction'][i]),mode+' model replay');a=(p[:,None,:]==x[None,:,:]).all(-1).mean(0) if mode=='random' else (p==x).all(-1);check(abs(a[~tr].mean()-r['test'])<1e-12,mode+' heldout')
for r in json.loads((R/'results/isolated.json').read_text()):
 s=r['seed'];z=np.load(R/'logs'/f'isolated_{s}.npz');w=np.load(R/'models'/f'isolated_{s}.npz');x=z['state'];tr=z['train'];ev=z['events'];check(len({r['alpha_pid'],r['beta_pid'],r['parent_pid']})==3,str(s)+' distinct pid');check(np.all(tr[ev[...,0]]),str(s)+' no heldout');check(np.all((x[ev[...,0]]==ev[...,4:7]).all(-1)==ev[...,7]),str(s)+' reward');
 def replay(v,k):return (np.tanh(oh(v)@w[k+'.0.weight'].T+w[k+'.0.bias'])@w[k+'.2.weight'].T+w[k+'.2.bias']).reshape(-1,3,4).argmax(-1)
 m=replay(x,'a');p=replay(m,'b');check(np.array_equal(m,z['message']),str(s)+' replay sender');check(np.array_equal(p,z['prediction']),str(s)+' replay receiver');check(np.array_equal(replay(np.zeros_like(m),'b'),z['ablation']),str(s)+' ablation');check(exact(x[~tr],p[~tr])==r['test'],str(s)+' test metric')
(R/'results/verification.json').write_text(json.dumps(dict(checks=checks,failures=fail,details=details,independence='Independent evaluation source, same host and shared artifacts; no external provider attestation.'),indent=2));print(checks,len(fail),fail[:10]);assert not fail
