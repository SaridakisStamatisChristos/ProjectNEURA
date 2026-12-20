"""Independent seed-level O1 confirmation, raw array and metric replay."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np

def sha(a):return hashlib.sha256(a.dtype.str.encode()+json.dumps(list(a.shape),separators=(',',':')).encode()+a.tobytes(order='C')).hexdigest()
def read(path):return json.loads(path.read_text())
def replay(root,group,seeds,arms,truth,fac,splits,pairs):
    rt=read(root/'runtime.json');raw=dict(np.load(root/'raw.npz',allow_pickle=False));assert rt['seeds']==seeds and rt['arms']==arms
    assert {k:sha(v) for k,v in raw.items()}==rt['array_hashes'];assert all(np.array_equal(v,raw[k]) for k,v in [('truth',truth),('factors',fac),('splits',splits),('pairs',pairs)])
    assert all(np.isfinite(v).all() for k,v in raw.items() if k!='splits');assert len(raw)==6+4*len(seeds)*len(arms)
    assert np.mean((raw['analytic']-truth)**2)<1e-12;assert raw['persistence'].shape==truth.shape
    b,c,j,f=pairs.T;tr=np.repeat(splits=='train',3);assert not set(np.flatnonzero(splits=='train'))&set(pairs[:,:2].ravel());rows={}
    for arm in arms:
        for seed in seeds:
            name=f'{arm}_{seed}';pred=raw[name];z=raw[name+'_z'].reshape(len(tr),-1);coef=raw[name+'_coef'];pr=raw[name+'_probe'];d=np.column_stack((np.ones(len(z)),z));reg=np.eye(d.shape[1])*np.sqrt(1e-3);reg[0,0]=0
            ind=np.linalg.lstsq(np.vstack((d[tr],reg)),np.vstack((fac.reshape(-1,3)[tr],np.zeros((d.shape[1],3)))),rcond=None)[0];assert np.allclose(ind,coef,rtol=1e-7,atol=1e-7) and np.allclose((d@coef).reshape(fac.shape),pr,rtol=0,atol=1e-10)
            npar=1278 if group=='capacity' else {'learned':1285,'opaque':354,'raw':354,'supervised':354,'raw_full':1058}[arm];assert rt['metadata'][name]['trainable_parameters']==npar and pred.shape==truth.shape and z.shape[1]==(25 if arm=='raw_full' else 3)
            delta=(pred[c]-pred[b])-(truth[c]-truth[b]);mask=np.arange(3)[None,:]!=j[:,None]
            row=dict(mse={s:float(np.mean((pred[splits==s]-truth[splits==s])**2)) for s in np.unique(splits)},target_delta_mse=float(np.mean(delta[np.arange(len(j)),j]**2)),untouched_delta_mse=float(np.mean(delta[mask]**2)),probe={})
            for s in np.unique(splits):
                y=fac[splits==s].reshape(-1,3);yp=pr[splits==s].reshape(-1,3);mse=np.mean((y-yp)**2,axis=0);row['probe'][s]=dict(mse=mse.tolist(),r2=(1-mse/np.var(y,axis=0)).tolist())
            rows[name]=row
    return rows,len(raw)
def values(rows,arm,seeds):
    return np.array([[rows[f'{arm}_{s}']['mse']['combined'],rows[f'{arm}_{s}']['target_delta_mse'],np.mean(rows[f'{arm}_{s}']['probe']['combined']['r2'])] for s in seeds])
def sign_test(x):
    pos=int(np.sum(x>0));neg=int(np.sum(x<0));n=pos+neg
    return min(1.,sum(math.comb(n,k) for k in range(pos,n+1))/2**n) if n else 1.
def infer(learned,controls,idx):
    out={};pvals={};labels=('prediction','intervention','probe')
    for arm,c in controls.items():
        margin=np.column_stack((.9*c[:,:2]-learned[:,:2],learned[:,2]-c[:,2]));med=np.median(learned,axis=0);cm=np.median(c,axis=0);original=np.r_[med[:2]<=.9*cm[:2],med[2]>cm[2]]
        for i,k in enumerate(labels):
            x=margin[:,i];key=f'{arm}:{k}';lo,hi=np.percentile(x[idx].mean(axis=1),[2.5,97.5]);p=sign_test(x);pvals[key]=p;out[key]=dict(seed_margins=x.tolist(),mean_margin=float(x.mean()),ci95=[float(lo),float(hi)],positive=int(np.sum(x>0)),negative=int(np.sum(x<0)),ties=int(np.sum(x==0)),sign_p=p,original_median_criterion=bool(original[i]))
    prev=0.
    for i,(k,p) in enumerate(sorted(pvals.items(),key=lambda z:(z[1],z[0]))):
        prev=min(1.,max(prev,p*(len(pvals)-i)));out[k]['holm_p']=prev;out[k]['supported']=out[k]['original_median_criterion'] and out[k]['ci95'][0]>0 and prev<.05
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--root',type=Path,required=True);a=p.parse_args();cfg=read(a.protocol);seeds=cfg['seeds'];meta=read(a.data/'metadata.json');splits=np.array([r['split'] for r in meta['records']]);pairs=np.array([[p['base'],p['counterfactual'],p['object'],p['factor']] for p in meta['pairs']]);truth=np.load(a.data/'outcomes.npz',allow_pickle=False)['query_kinematics'][...,2:];fac=np.load(a.data/'observer_truth.npz',allow_pickle=False)['factors'];assert len(seeds)==len(set(seeds)) and len(pairs)==128
    primary,n1=replay(a.root/'primary','primary',seeds,cfg['arms']['primary'],truth,fac,splits,pairs);capacity,n2=replay(a.root/'capacity','capacity',seeds,cfg['arms']['capacity'],truth,fac,splits,pairs)
    idx=np.random.default_rng(7199).integers(0,len(seeds),(20000,len(seeds)));l=values(primary,'learned',seeds);main=infer(l,{c:values(primary,c,seeds) for c in ('opaque','raw')},idx);wide=infer(l,{c:values(capacity,c,seeds) for c in ('opaque','raw')},idx)
    medians={group:{arm:np.median(values(rows,arm,seeds),axis=0).tolist() for arm in cfg['arms'][group]} for group,rows in [('primary',primary),('capacity',capacity)]}
    result=dict(metric_replay='PASS',scientific_outcome='SUPPORTED_BOUNDED' if all(x['supported'] for x in main.values()) else 'NOT_SUPPORTED',pilot_outcome='NOT_SUPPORTED',seeds=seeds,model_runs=len(seeds)*(len(cfg['arms']['primary'])+len(cfg['arms']['capacity'])),logical_arrays=n1+n2,median_columns=['combined_mse','target_delta_mse','combined_probe_mean_r2'],medians=medians,primary_inference=main,wide_sensitivity=wide,seed_metrics={'primary':primary,'capacity':capacity},scope='Disjoint training seeds, same frozen O0 dataset; no independent dataset, visual invariance, or external provider replication.')
    (a.root/'confirmation_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='seed_metrics'},indent=2))
if __name__=='__main__':main()
