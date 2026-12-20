import json, hashlib, sys
from pathlib import Path
import numpy as np
out=Path(sys.argv[1]); data=Path(sys.argv[2]); r=np.load(out/'raw.npz',allow_pickle=False); s=json.loads((out/'summary.json').read_text()); proto=json.loads((out/'o2_protocol.json').read_text()); m=json.loads((data/'metadata.json').read_text());u=np.load(data/'outcomes.npz',allow_pickle=False)
manifest=json.loads((out/'manifest.json').read_text()); assert set(manifest)==set(r.files)
for k in r.files:
 x=r[k]; h=hashlib.sha256();h.update(x.dtype.str.encode());h.update(json.dumps(list(x.shape),separators=(',',':')).encode());h.update(x.tobytes());assert h.hexdigest()==manifest[k],k
truth=u['query_kinematics'][:,:,2:].reshape(-1,6);aff=u['affordance_outcomes']; splits=np.array([v['split'] for v in m['records']]);train=splits=='train';mu=truth[train].mean(axis=0);sd=np.maximum(truth[train].std(axis=0),1e-10); y=(truth-mu)/sd
assert np.array_equal(truth,r['truth']) and np.array_equal(aff,r['aff']) and np.array_equal(splits,r['splits']); assert np.array_equal(mu,r['mu']) and np.array_equal(sd,r['sd']); pairs=np.array([[p['base'],p['counterfactual'],p['object'],p['factor']] for p in m['pairs']]); assert np.array_equal(pairs,r['pairs']); base,cf,j,_=pairs.T; actual=(truth[cf]-truth[base]).reshape(-1,3,2)
checks=0;worst=0.; entropy_checks=0

def compare(x,z):
 global checks,worst
 delta=abs(float(x)-float(z)); worst=max(worst,delta); assert delta<1e-12,(x,z);checks+=1

for seed in proto['seeds']:
 idx=r[f'{seed}_idx'];slots=r[f'{seed}_slots'];assert np.array_equal(idx[np.arange(len(y)),slots],np.arange(len(y))); assert all(len(set(row))==4 for row in idx); assert np.all(splits[idx]==splits[:,None]);
 for name in ('wire_shuffle','nuisance_shuffle'):
  for p in r[f'{seed}_{name}']: assert sorted(p.tolist())==list(range(len(y))) and np.all(p!=np.arange(len(y))) and np.array_equal(splits[p],splits)
 for arm in proto['arms']:
  a=s['per_seed'][str(seed)][arm];ts=[]
  for view in range(2):
   pre=f'{seed}_{arm}_v{view}_';t=r[pre+'tokens'];ts.append(t);assert t.shape==(len(y),3) and np.all((0<=t)&(t<=15)); p=r[pre+'pred'];l=r[pre+'aff_logits'];ps=r[pre+'shuffle_pred'];ls=r[pre+'shuffle_aff_logits'];
   if arm=='silent': assert np.all(t==0) and np.array_equal(p,ps) and np.array_equal(l,ls)
   for kind,pr,lo in [('main',p,l),('shuffled',ps,ls)]:
    physical=pr*sd+mu; ref=np.argmin(np.sum((pr[:,None]-y[idx])**2,axis=-1),axis=1); labels=np.stack([lo[:,lo0:hi].argmax(1) for lo0,hi in [(0,3),(3,5),(5,7),(7,9),(9,11)]],axis=1)
    for split in np.unique(splits):
     q=splits==split;v=a[str(view)][split][kind];compare(np.mean((physical[q]-truth[q])**2),v['mse']);compare(np.mean(ref[q]==slots[q]),v['reference']);compare(np.mean(labels[q]==aff[q]),v['affordance'])
     if kind=='main':
      _,cnt=np.unique(t[q],return_counts=True);prob=cnt/cnt.sum();compare(-np.dot(prob,np.log2(prob)),a[str(view)][split]['pooled_token_entropy_bits']);entropy_checks+=1
   delta=((p[cf]-p[base])*sd).reshape(-1,3,2);z=a[str(view)]['intervention'];compare(np.mean((delta[np.arange(len(j)),j]-actual[np.arange(len(j)),j])**2),z['target_delta_mse']);changed=t[base]!=t[cf];compare(np.mean(changed[np.arange(len(j)),j]),z['designated_slot_change']);compare(np.mean(changed[np.arange(3)[None,:]!=j[:,None]]),z['other_slot_change'])
  for split in np.unique(splits):
   q=splits==split;compare(np.mean(np.all(ts[0][q]==ts[1][q],axis=1)),a['cross_view'][split])
for arm in proto['arms']:
 for view in range(2):
  for k in ('mse','reference','affordance'):compare(np.median([s['per_seed'][str(seed)][arm][str(view)]['combined']['main'][k] for seed in proto['seeds']]),s['median_combined'][arm][str(view)][k])
 compare(np.median([s['per_seed'][str(seed)][arm]['cross_view']['combined'] for seed in proto['seeds']]),s['median_combined'][arm]['agreement'])
print(json.dumps(dict(status='PASS',arrays=len(r.files),metric_comparisons=checks,entropy_comparisons=entropy_checks,max_abs_error=worst,median_combined=s['median_combined'],pilot_screen=s['pilot_screen'],scope='Independent array/metric replay only; no model-weight replay or external independence'),indent=2))
