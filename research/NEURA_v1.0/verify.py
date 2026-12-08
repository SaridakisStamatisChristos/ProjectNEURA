"""Independent metric implementation and NumPy forward replay of trained models.
Does not import experiment.py. Same host/files; not external independent replication.
"""
from collections import Counter
from pathlib import Path
import json, math, itertools
import numpy as np
import torch
R=Path(__file__).resolve().parent
rows=json.loads((R/'results/runs.json').read_text()); checks=[]; failures=[]
def check(tag,condition):
 checks.append(tag)
 if not condition:failures.append(tag)
def accuracy(x,y):return sum(tuple(a)==tuple(b) for a,b in zip(x,y))/len(x) if len(x) else None
def H(x):
 c=Counter(map(tuple,x));return -sum((n/len(x))*math.log2(n/len(x)) for n in c.values())
def replay(weights,m,d,l,mode):
 if mode=='quant':z=m.astype(np.float32)/3
 elif mode=='float':z=m.astype(np.float32)
 else:z=np.eye(4,dtype=np.float32)[m].reshape(len(m),-1)
 w={k:v.numpy() for k,v in weights.items()};h=np.tanh(z@w['net.0.weight'].T+w['net.0.bias']);return (h@w['net.2.weight'].T+w['net.2.bias']).reshape(-1,d,4).argmax(-1)
def replay_alpha(weights,x,d,l,mode):
 if mode=='opaque':z=np.eye(4**d,dtype=np.float32)[(x*np.array([4**i for i in range(d)])).sum(1)]
 else:z=np.eye(4,dtype=np.float32)[x].reshape(len(x),-1)
 w={k:v.numpy() for k,v in weights.items()};h=np.tanh(z@w['net.0.weight'].T+w['net.0.bias']);a=h@w['net.2.weight'].T+w['net.2.bias']
 if mode in ('quant','float'):
  a=1/(1+np.exp(-a));return np.rint(a*3).astype(int) if mode=='quant' else a
 return a.reshape(-1,l,4).argmax(-1)
def same(a,b):return a==b if a is None or b is None else abs(a-b)<1e-8
for r in rows:
 key=f"{r['name']}_{r['seed']}"; d=r['d'];l=r['length'];mode=r['mode'];ev=np.load(R/'logs'/f'{key}_eval.npz');trn=np.load(R/'logs'/f'{key}_train.npz');x,m,p,tr=(ev[k] for k in ('state','message','prediction','train_mask'));te=~tr
 check(key+'/grid',set(map(tuple,x))==set(itertools.product(range(4),repeat=d)))
 expected=np.ones(len(x),bool) if d<3 else x.sum(1)%4!=0
 if r.get('split_mode')=='random16':
  expected=np.ones(len(x),bool);expected[np.random.default_rng(r['seed']+90000).permutation(len(x))[:16]]=False
 check(key+'/split',np.array_equal(tr,expected));check(key+'/no_heldout_train',all(tuple(a) in set(map(tuple,x[tr])) for a in np.unique(trn['state'].reshape(-1,d),axis=0)))
 check(key+'/training_reward',np.allclose((trn['state']==trn['prediction']).mean(-1),trn['reward']))
 check(key+'/channel_shape',m.shape==(len(x),l) and trn['message'].shape[-1]==l);check(key+'/alphabet',bool(np.all((m>=0)&(m<=(1 if mode=='float' else 3)))) and bool(np.all((trn['message']>=0)&(trn['message']<=(1 if mode=='float' else 3)))))
 check(key+'/train_acc',same(accuracy(x[tr],p[tr]),r['train_accuracy']));check(key+'/test_acc',same(accuracy(x[te],p[te]),r['test_accuracy']));check(key+'/full_acc',same(accuracy(x,p),r['full_accuracy']))
 check(key+'/entropy',same(H(m),r['entropy_bits']));check(key+'/mi',same(H(x)+H(m)-H(np.column_stack((x,m))),r['mi_bits']))
 weights=torch.load(R/'models'/f'{key}.pt',map_location='cpu',weights_only=True);check(key+'/parameter_separation',not any(a.data_ptr()==b.data_ptr() for a in weights['alpha'].values() for b in weights['beta'].values()))
 a_pred=replay_alpha(weights['alpha'],x,d,l,mode);check(key+'/alpha_replay',np.allclose(a_pred,m,rtol=1e-5,atol=1e-6) if mode=='float' else np.array_equal(a_pred,m));check(key+'/replay',np.array_equal(replay(weights['beta'],m,d,l,mode),p));check(key+'/canonical_training_steps',r['channel_exact_checked_steps']==len(trn['state']));check(key+'/fixed',same(accuracy(x,ev['fixed_prediction']),r['fixed_baseline_full']))
 if mode!='float':check(key+'/capacity',r['full_accuracy']<=r['uniform_capacity_bound']+1e-12)
 for label,scores in r['controls'].items():
  q=ev[label+'_prediction'];mm=ev[label+'_message'];check(key+'/'+label+'/metric',same(accuracy(x,q),scores['full']) and same(accuracy(x[te],q[te]),scores['test']));check(key+'/'+label+'/replay',np.array_equal(replay(weights['beta'],mm,d,l,mode),q))
  if label.startswith('permutation'):check(key+'/'+label+'/multiset',Counter(map(tuple,mm))==Counter(map(tuple,m)))
 check(key+'/constant_channel',len(set(map(tuple,ev['no_communication_prediction'])))==1)
 if 'gamma' in r:
  for n,s in r['gamma'].items():
   g=np.load(R/'logs'/f"Gamma_{r['seed']}_{n}.npz");idx=g['subset'];gw=torch.load(R/'models'/f"Gamma_{r['seed']}_{n}.pt",weights_only=True);q=g['eval_prediction'];check(key+'/gamma'+n+'/subset',len(set(idx))==int(n) and tr[idx].all() and np.array_equal(g['message'],m[idx]));check(key+'/gamma'+n+'/replay',np.array_equal(replay(gw,m,d,l,mode),q));check(key+'/gamma'+n+'/accuracy',same(accuracy(x[te],q[te]),s['test_accuracy']))
report=dict(run_count=len(rows),checks=len(checks),failures=failures,method='Pure-Python Counter/accuracy and NumPy sender and receiver forward passes from saved weights; same host, model serialization and underlying artifact provenance; external independence not established.')
(R/'results/verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));raise SystemExit(bool(failures))
