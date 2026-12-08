"""Randomized source-code intervention and 4 generations of fresh agent pairs.
Supervised cultural transmission (not spontaneous emergence); shuffled controls preserve exact entropy and bijectivity at generation zero.
"""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np, torch as t, json,itertools, argparse,zipfile,io
from pathlib import Path
R=Path(__file__).parent;t.set_num_threads(1);t.use_deterministic_algorithms(True);E=t.nn.functional.one_hot

def run(parent):
 codes=[];source=[]
 with zipfile.ZipFile(parent) as z:
  for name in sorted(z.namelist()):
   if not name.startswith('NEURA_J/results/') or not name.endswith('.json') or '_shaped' not in name and '_exact' not in name:continue
   rows=json.loads(z.read(name))
   for i,r in enumerate([r for r in rows if r['step']==900]):
    if r['perfect']:
     stem=Path(name).stem;d=np.load(io.BytesIO(z.read(f'NEURA_J/logs/{stem}_900_eval.npz')));codes.append(d['message'][i]);source.append([stem,r['seed']]);X=d['state']
 assert len(codes)==7
 # paired design: identical seeds, same source and teaching states in both arms
 meta=[];orig=[];rng=[]
 for i,c in enumerate(codes):
  for rep in range(4):
   seed=1200+4*i+rep
   for arm in ['learned','shuffled']:
    q=np.random.default_rng(seed+100000);orig.append(c if arm=='learned' else c[q.permutation(64)]);meta.append(dict(source=source[i],rep=rep,seed=seed,arm=arm));rng.append(np.random.default_rng(seed+200000))
 orig=np.array(orig);n=len(orig);parent_code=orig.copy();allx=E(t.tensor(X),4).float().flatten(-2).expand(n,-1,-1);rows=[];models={};logs={};
 def init(seedoff):
  out=[]
  for i,o,j in [(12,48,0),(48,12,1)]:
   w=[];b=[]
   for m in meta:
    g=t.Generator().manual_seed(m['seed']+seedoff+100*j);w.append((t.rand(i,o,generator=g)*2-1)/i**.5);b.append((t.rand(1,o,generator=g)*2-1)/i**.5)
   out.extend([t.stack(w).requires_grad_(),t.stack(b).requires_grad_()])
  return out
 def net(x,p):return ((x.bmm(p[0])+p[1]).tanh().bmm(p[2])+p[3]).reshape(n,-1,3,4)
 def msg(x):return E(t.tensor(x),4).float().flatten(-2)
 def entropy(m):
  c=np.unique(m,axis=0,return_counts=True)[1]/64;return float(-(c*np.log2(c)).sum())
 def comp(m):
  # maximal per-slot per-attribute majority agreement over permutations, no decoder assumption
  return max(sum(sum(max(np.bincount(m[X[:,k]==v,j],minlength=4)) for v in range(4)) for j,k in enumerate(p)) for p in itertools.permutations(range(3)))/192
 for gen in range(1,5):
  teach=np.stack([r.choice(64,24,replace=False) for r in rng]);held=np.stack([~np.isin(np.arange(64),a) for a in teach]);ix=np.arange(n)[:,None];pm=parent_code[ix,teach];pa=init(10000+gen*1000);pb=init(20000+gen*1000);opt=t.optim.Adam(pa+pb,lr=.015);inputs=allx[ix,teach];targets=t.tensor(X[teach]);wire=msg(pm);teacher=t.tensor(pm);trace=[]
  for step in range(160):
   a=net(inputs,pa);b=net(wire,pb);loss=t.nn.functional.cross_entropy(a.reshape(-1,4),teacher.reshape(-1))+t.nn.functional.cross_entropy(b.reshape(-1,4),targets.reshape(-1));opt.zero_grad();loss.backward();opt.step()
   if step%20==0 or step==159:trace.append(np.stack([a.detach().argmax(-1).numpy(),b.detach().argmax(-1).numpy()],-1))
  with t.no_grad():
   child=net(allx,pa).argmax(-1).numpy();selfpred=net(msg(child),pb).argmax(-1).numpy();parentpred=net(msg(parent_code),pb).argmax(-1).numpy();originalpred=net(msg(orig),pb).argmax(-1).numpy();otherpred=net(msg(child[np.arange(n)^1]),pb).argmax(-1).numpy()
   for i,m in enumerate(meta):
    h=held[i];exact=lambda p:float((p[i,h]==X[h]).all(1).mean());rows.append(dict(**m,generation=gen,self_held=exact(selfpred),parent_held=exact(parentpred),original_held=exact(originalpred),opposite_arm_held=exact(otherpred),retention=float((child[i]==orig[i]).all(1).mean()),parent_agreement=float((child[i]==parent_code[i]).all(1).mean()),entropy=entropy(child[i]),compositional_consistency=comp(child[i]),unique=len(np.unique(child[i],axis=0))))
   for k,ps in [('a',pa),('b',pb)]:
    for j,v in enumerate(ps):models[f'g{gen}_{k}{j}']=v.detach().numpy()
  logs.update({f'g{gen}_{k}':v for k,v in dict(teach=teach,teacher_message=pm,child=child,self_prediction=selfpred,parent_prediction=parentpred,original_prediction=originalpred,opposite_prediction=otherpred,training_trace=np.array(trace)).items()});parent_code=child
  print('generation',gen,{arm:{k:round(float(np.mean([r[k] for r in rows if r['generation']==gen and r['arm']==arm])),4) for k in ('self_held','parent_held','original_held','retention','entropy')} for arm in ['learned','shuffled']},flush=True)
 np.savez_compressed(R/'logs/population.npz',state=X,original=orig,**logs);np.savez_compressed(R/'models/population.npz',**models);(R/'results/population.json').write_text(json.dumps(rows,indent=2));(R/'results/population_design.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--parent',default=str(R.parent/'NEURA_Research_Package_v1.1.zip'));run(p.parse_args().parent)
