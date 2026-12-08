"""Independent checks of learned lexical maps, Gamma and novel-task evidence."""
import json,itertools
from pathlib import Path
from collections import Counter
import numpy as np
import torch
R=Path(__file__).resolve().parent
E=json.loads((R/'results/extended.json').read_text());errors=[];count=0
def ck(tag,p):
 global count
 count+=1
 if not p:errors.append(tag)
def fwd(w,m,d=3,k=4,prefix='net.'):
 a={n:v.numpy() for n,v in w.items()};h=np.tanh(np.eye(4,dtype=np.float32)[m].reshape(len(m),-1)@a[prefix+'0.weight'].T+a[prefix+'0.bias']);return (h@a[prefix+'2.weight'].T+a[prefix+'2.bias']).reshape(-1,d,k).argmax(-1)
def exact(a,b):return float((a==b).all(1).mean())
def zread(name,seed):return np.load(R/'logs'/f'{name}_{seed}_eval.npz')
for o in E['observer']:
 tag=f"{o['name']}/{o['seed']}";z=zread(o['name'],o['seed']);x=z['state'];m=z['message'];tr=z['train_mask'];q=np.full(x.shape,-1);ck(tag+'/distinct_attributes',set(r['attribute'] for r in o['mapping'])=={0,1,2})
 for r in o['mapping']:
  j,k=r['position'],r['attribute'];dic={int(a):v for a,v in r['dictionary'].items()};ck(tag+f'/slot{j}/train_only_majority',all(Counter(x[tr & (m[:,j]==s),k])[v]==max(Counter(x[tr & (m[:,j]==s),k]).values()) for s,v in dic.items()));q[:,k]=[dic.get(int(s),-1) for s in m[:,j]]
 ck(tag+'/heldout',exact(x[~tr],q[~tr])==o['heldout_exact']);ck(tag+'/seen',exact(x[tr],q[tr])==o['seen_exact']);ck(tag+'/factorization',bool(np.all(q==x) and np.all(z['prediction']==x) and all(len(r['dictionary'])==4 and len(set(r['dictionary'].values()))==4 for r in o['mapping']))==o['perfect_factorization'])
for r in E['reward_gamma']:
 seed,n=r['seed'],r['n'];tag=f'Gamma_reward_{seed}_{n}';z=np.load(R/'logs'/f'{tag}.npz');orig=zread('C_reward',seed);idx=z['subset'];x=orig['state'];tr=orig['train_mask'];m=orig['message'];w=torch.load(R/'models'/f'{tag}.pt',weights_only=True);p=fwd(w,m);ck(tag+'/subset',len(set(idx))==n and tr[idx].all() and np.array_equal(z['message'],m[idx]) and np.array_equal(z['state'],x[idx]));ck(tag+'/reward',np.allclose((z['actions']==z['state']).mean(-1),z['rewards']));ck(tag+'/replay',np.array_equal(p,z['eval_prediction']));ck(tag+'/test',exact(x[~tr],p[~tr])==r['test_accuracy']);ck(tag+'/nested',n==48 or set(idx).issubset(set(np.load(R/'logs'/f'Gamma_reward_{seed}_{24 if n==12 else 48}.npz')['subset'])))
for r in E['novel_tasks']:
 seed=r['seed'];tag=f'NovelTask_{seed}';z=np.load(R/'logs'/f'{tag}.npz');x=z['state'];tr=z['train_mask'];m=z['message'];w=torch.load(R/'models'/f'{tag}.pt',weights_only=True);p=fwd(w,m,k=2,prefix='');y=np.array([(int(a==b),int((a+b+c)%2==0),int(a<b)) for a,b,c in x]);ck(tag+'/labels',np.array_equal(y,z['labels']));ck(tag+'/replay',np.array_equal(p,z['eval_prediction']));ck(tag+'/metrics',np.allclose((p[~tr]==y[~tr]).mean(0),r['test_accuracy']));ck(tag+'/baseline',np.allclose((z['majority']==y[~tr]).mean(0),r['majority_accuracy']))
for r in E['crossplay']:
 a,b=r['sender'],r['receiver'];tag=f'crossplay/{a}/{b}';z=zread('C_reward',a);w=torch.load(R/'models'/f'C_reward_{b}.pt',weights_only=True)['beta'];p=fwd(w,z['message']);ck(tag+'/replay',np.array_equal(p,r['predictions']));ck(tag+'/acc',exact(z['state'],p)==r['full_accuracy'])
report={'checks':count,'failures':errors,'independence':'Independent implementation of evaluation on same host and checkpoint, not an external laboratory.'};(R/'results/verification_extended.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));raise SystemExit(bool(errors))
