"""Replay capacity sensitivity from raw outputs without importing training code."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def sha(a):return hashlib.sha256(a.dtype.str.encode()+json.dumps(list(a.shape),separators=(',',':')).encode()+a.tobytes(order='C')).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--primary',type=Path,required=True);a=p.parse_args();rt=json.loads((a.out/'runtime.json').read_text());raw=dict(np.load(a.out/'raw.npz',allow_pickle=False));primary=json.loads((a.primary/'summary.json').read_text());assert {k:sha(v) for k,v in raw.items()}==rt['array_hashes'];truth=np.load(a.data/'outcomes.npz',allow_pickle=False)['query_kinematics'][...,2:];fac=np.load(a.data/'observer_truth.npz',allow_pickle=False)['factors'];meta=json.loads((a.data/'metadata.json').read_text());splits=np.array([r['split'] for r in meta['records']]);pairs=np.array([[p['base'],p['counterfactual'],p['object'],p['factor']] for p in meta['pairs']]);assert all(np.array_equal(v,raw[k]) for k,v in [('truth',truth),('factors',fac),('splits',splits),('pairs',pairs)]);b,c,j,f=pairs.T;tr=np.repeat(splits=='train',3);result={};assert rt['arms']==['opaque','raw','supervised'] and rt['seeds']==[7101,7102,7103,7104,7105]
    for arm in rt['arms']:
        for seed in rt['seeds']:
            name=f'{arm}_{seed}';pred=raw[name];z=raw[name+'_z'].reshape(-1,3);coef=raw[name+'_coef'];pr=raw[name+'_probe'];d=np.column_stack((np.ones(len(z)),z));reg=np.eye(4)*np.sqrt(1e-3);reg[0,0]=0;ind=np.linalg.lstsq(np.vstack((d[tr],reg)),np.vstack((fac.reshape(-1,3)[tr],np.zeros((4,3)))),rcond=None)[0];assert np.allclose(ind,coef,rtol=1e-7,atol=1e-7) and np.allclose((d@coef).reshape(fac.shape),pr,rtol=0,atol=1e-10);assert rt['metadata'][name]['trainable_parameters']==1278 and pred.shape==truth.shape and np.isfinite(pred).all();delta=(pred[c]-pred[b])-(truth[c]-truth[b]);mask=np.arange(3)[None,:]!=j[:,None];row=dict(mse={s:float(np.mean((pred[splits==s]-truth[splits==s])**2)) for s in np.unique(splits)},target_delta_mse=float(np.mean(delta[np.arange(len(j)),j]**2)),untouched_delta_mse=float(np.mean(delta[mask]**2)),probe={})
            for s in np.unique(splits):
                y=fac[splits==s].reshape(-1,3);yp=pr[splits==s].reshape(-1,3);mse=np.mean((y-yp)**2,axis=0);row['probe'][s]=dict(mse=mse.tolist(),r2=(1-mse/np.var(y,axis=0)).tolist())
            result[name]=row
    med={arm:dict(combined_mse=float(np.median([result[f'{arm}_{s}']['mse']['combined'] for s in rt['seeds']])),target_delta_mse=float(np.median([result[f'{arm}_{s}']['target_delta_mse'] for s in rt['seeds']])),combined_probe_mean_r2=float(np.median([np.mean(result[f'{arm}_{s}']['probe']['combined']['r2']) for s in rt['seeds']]))) for arm in rt['arms']};summary=dict(metric_replay='PASS',scope='Post-primary sensitivity, same dataset and seeds, not independent confirmation.',primary_scientific_outcome=primary['scientific_outcome'],primary_learned=primary['medians']['learned'],medians=med,seed_metrics=result);(a.out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='seed_metrics'},indent=2))
if __name__=='__main__':main()
