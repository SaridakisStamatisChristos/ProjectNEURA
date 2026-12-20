"""Local O1 falsification: poison hidden observer values and held-out targets.
Separate implementation of dataset preparation; no use of primary main()."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import torch
from o1_predict import fit

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--primary',type=Path,required=True);p.add_argument('--capacity',type=Path,required=True);args=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with np.load(args.data/'observations.npz',allow_pickle=False) as a:
        k,a0,q=[a[x] for x in ('kinematics','actions','query_actions')]
    with np.load(args.data/'outcomes.npz',allow_pickle=False) as a:y=a['query_kinematics'][...,2:]
    with np.load(args.data/'observer_truth.npz',allow_pickle=False) as a:f=a['factors']
    meta=json.loads((args.data/'metadata.json').read_text());splits=np.array([r['split'] for r in meta['records']]);tr=np.flatnonzero(np.repeat(splits=='train',3));held=np.flatnonzero(np.repeat(splits!='train',3))
    assert len(tr)==1536 and len(held)==2688 and not set(tr)&set(held)
    # Independently construct each object's history by indexing, not transpose/reshape.
    x=np.array([np.r_[k[i,:,j,:].ravel(),a0[i,:,j,:].ravel()] for i in range(len(k)) for j in range(3)])
    ctx=np.array([np.r_[k[i,-1,j,2:],q[i,j]] for i in range(len(k)) for j in range(3)])
    def std(z):return (z-np.mean(z[tr],axis=0))/np.maximum(np.std(z[tr],axis=0),1e-10)
    x,ctx,yn,oracle=[std(v) for v in (x,ctx,y.reshape(-1,2),f.reshape(-1,3))];poison=yn.copy();poison[held]=np.nan;bad_oracle=np.full_like(oracle,np.nan)
    result={}
    for arm in ('learned','opaque','raw'):
        baseline,z,_=fit(x,ctx,yn,oracle,tr,arm,7101)
        changed,z2,_=fit(x,ctx,poison,bad_oracle,tr,arm,7101)
        assert np.isfinite(changed).all() and np.array_equal(baseline,changed) and np.array_equal(z,z2),arm
        result[arm]={'poisoned_observer_and_heldout_targets_prediction_equal':True,'representation_equal':True,'seed':7101}
    primary=json.loads((args.primary/'summary.json').read_text());cap=json.loads((args.capacity/'summary.json').read_text());comparison={}
    for group,data in [('primary',primary),('wide',cap)]:
        for control in ('opaque','raw'):
            pairs=[]
            for seed in range(7101,7106):
                l=primary['seed_metrics'][f'learned_{seed}'];r=data['seed_metrics'][f'{control}_{seed}'];pairs.append([l['mse']['combined']<r['mse']['combined'],l['target_delta_mse']<r['target_delta_mse']])
            comparison[group+'_'+control]={'prediction_wins':sum(a for a,b in pairs),'intervention_wins':sum(b for a,b in pairs),'n':len(pairs)}
    payload={'result':'PASS','poisoning':result,'train_objects':len(tr),'heldout_objects':len(held),'paired_seed_descriptive_wins':comparison,'scope':'Same runtime and one seed per poisoning arm; independent input indexing; no external provider independence. Descriptive paired wins, no significance claim.'};args.out.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n');print(json.dumps(payload,indent=2))
if __name__=='__main__':main()
