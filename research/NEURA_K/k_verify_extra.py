"""Supplementary verification of source identity, free-running replay, cross-play and evidence specimen."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,json,zipfile,io,itertools,sys
from collections import Counter
R=Path(__file__).parent;checks=Counter();failures=[]
def check(x,k):
 checks[k]+=1
 if not bool(x):failures.append(k)
def net(x,p):return np.tanh(x@p[0]+p[1])@p[2]+p[3]
def E(x):return np.eye(4,dtype='f')[x].reshape(*x.shape[:-1],12)
def run(parent):
 with zipfile.ZipFile(parent) as z:
  for tag,ng in [('population',4),('turnover',3)]:
   d=np.load(R/'logs'/f'{tag}.npz');m=np.load(R/'models'/f'{tag}.npz');meta=json.loads((R/'results'/f'{tag}_design.json').read_text());X=d['state'];n=len(meta)
   for i,item in enumerate(meta):
    stem,s=item['source'];src=np.load(io.BytesIO(z.read(f'NEURA_J/logs/{stem}_900_eval.npz')));j=list(src['seeds']).index(s);c=src['message'][j];check(np.array_equal(src['state'],X),'source_state_identity');check(np.array_equal(src['prediction'][j],X),'source_perfect_receiver');
    if item['arm']=='learned':check(np.array_equal(c,d['original'][i]),'source_message_identity')
    else:check(np.array_equal(c[np.random.default_rng(item['seed']+100000).permutation(64)],d['original'][i]),'source_randomization_replay')
   for g in range(1,ng+1):
    child=d[f'g{g}_child'];pre=f'g{g}_b';teach=d[f'g{g}_'+('teach' if tag=='population' else 'train')];cross=np.load(R/'logs'/f'{tag}_crossplay_g{g}.npz');
    for i in range(n):
     p=[m[pre+str(j)][i] for j in range(4)];q=net(E(child),p).reshape(n,64,3,4).argmax(-1);mask=~np.isin(np.arange(64),teach[i]);check(np.array_equal(q,cross['prediction'][i]),'crossplay_prediction');check(np.array_equal((q[:,mask]==X[mask]).all(-1).mean(-1),cross['accuracy'][i]),'crossplay_metric')
  # explicit selected perfect lineage specimen, training-only dictionary followed by full-domain replay
  d=np.load(R/'logs/population.npz');i=4;g=4;X=d['state'];m=d[f'g{g}_child'][i];p=d[f'g{g}_self_prediction'][i];tr=np.isin(np.arange(64),d[f'g{g}_teach'][i]);best=None
  for perm in itertools.permutations(range(3)):
   D=[];y=np.full_like(X,-1)
   for j,k in enumerate(perm):
    dd={int(s):int(np.bincount(X[tr&(m[:,j]==s),k],minlength=4).argmax()) for s in np.unique(m[tr,j])};D.append(dd);y[:,k]=[dd.get(int(s),-1) for s in m[:,j]]
   score=(y[tr]==X[tr]).sum()
   if best is None or score>best[0]:best=(score,perm,D,y)
  _,perm,D,y=best;check(np.array_equal(y,X),'specimen_observer_full');check(np.array_equal(p,X),'specimen_receiver_full');check(np.array_equal(m,d['original'][i]),'specimen_lineage_retention');check(all(len(dd)==4 and len(set(dd.values()))==4 for dd in D),'specimen_dictionary_bijection')
  specimen=dict(source=['modular_factor_exact',218],seed=1202,generation=4,method='supervised transmission, selected post hoc; not a new emergence',slot_to_attribute=list(perm),dictionary=D,examples=[dict(state=X[j].tolist(),message=m[j].tolist(),prediction=p[j].tolist(),heldout=bool(not tr[j])) for j in range(64)]);(R/'results/specimen.json').write_text(json.dumps(specimen,indent=2))
  for s in range(1601,1604):
   d=np.load(R/'logs'/f'free_{s}.npz');md=np.load(R/'models'/f'free_{s}.npz');ref=np.load(R/'logs'/f'matched_{s}.npz');X=d['state'];tr=X.sum(1)%4!=0;check(np.array_equal(d['events'][...,0],ref['events'][...,0]),'free_shared_tape');check(np.array_equal(d['events'][...,:7],ref['events']),'free_numpy_exact_replay');
   for prefix in ['numpy','torch']:
    p=[md[prefix+str(j)] for j in range(8)];a=net(np.eye(4)[X].reshape(64,12),p[:4]).reshape(64,3,4).argmax(-1);b=net(np.eye(4)[a].reshape(64,12),p[4:]).reshape(64,3,4).argmax(-1);check(np.array_equal(a,d[prefix+'_message']),'free_sender_replay');check(np.array_equal(b,d[prefix+'_prediction']),'free_receiver_replay')
   t=d['trace'];ev=d['events'];check(np.allclose(t[:,3],(ev[...,1:4]==ev[...,7:10]).mean((1,2))), 'free_action_agreement');check(np.allclose(t[:,4],(ev[...,4:7]==ev[...,10:13]).mean((1,2))), 'free_action_agreement')
 result=dict(checks=dict(checks),total=sum(checks.values()),failures=failures);(R/'results/verification_extra.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));assert not failures
if __name__=='__main__':run(Path(sys.argv[1]) if len(sys.argv)>1 else R.parent/'NEURA_Research_Package_v1.1.zip')
