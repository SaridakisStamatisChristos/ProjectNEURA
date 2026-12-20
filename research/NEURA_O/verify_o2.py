import argparse, hashlib, json
from pathlib import Path
import numpy as np

def sha(a):
    return hashlib.sha256(a.dtype.str.encode()+json.dumps(list(a.shape),separators=(',',':')).encode()+a.tobytes(order='C')+b'').hexdigest()
def evaluate(p,l,truth,aff,candidates,slots,mu,sd,ix):
    physical=p*sd+mu; ref=np.argmin(((p[:,None]-(truth[candidates]-mu)/sd)**2).mean(-1),1)
    labels=np.column_stack([v.argmax(1) for v in np.split(l,[3,5,7,9],axis=1)])
    return dict(mse=float(np.mean((physical[ix]-truth[ix])**2)),reference=float(np.mean(ref[ix]==slots[ix])),affordance=float(np.mean(labels[ix]==aff[ix])))
def main():
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();cfg=json.loads(a.protocol.read_text());m=json.loads((a.data/'metadata.json').read_text());u=np.load(a.data/'outcomes.npz',allow_pickle=False);r=np.load(a.out/'raw.npz',allow_pickle=False)
    assert {k:sha(r[k]) for k in r.files}==json.loads((a.out/'manifest.json').read_text());splits=np.array([x['split'] for x in m['records']]);N=len(splits);truth=u['query_kinematics'][...,2:].reshape(N,6);aff=u['affordance_outcomes'];tr=splits=='train';mu=truth[tr].mean(0);sd=np.maximum(truth[tr].std(0),1e-10);pairs=np.array([[x['base'],x['counterfactual'],x['object'],x['factor']] for x in m['pairs']])
    for key,v in [('truth',truth),('aff',aff),('splits',splits),('mu',mu),('sd',sd),('pairs',pairs)]:assert np.array_equal(r[key],v),key
    base,cf,obj,_=pairs.T; actual=(truth[cf]-truth[base]).reshape(-1,3,2); report={}
    for seed in cfg['seeds']:
        ix=r[f'{seed}_idx'];slots=r[f'{seed}_slots'];assert ix.shape==(N,4) and np.all(ix[np.arange(N),slots]==np.arange(N)) and np.all(np.diff(np.sort(ix,axis=1),axis=1)>0) and np.all(splits[ix]==splits[:,None])
        for key in ('wire_shuffle','nuisance_shuffle'):
            for q in r[f'{seed}_{key}']:assert np.all(q!=np.arange(N)) and len(np.unique(q))==N and np.array_equal(splits[q],splits)
        report[str(seed)]={}
        for arm in cfg['arms']:
            d={};tokens=[]
            for view in range(2):
                prefix=f'{seed}_{arm}_v{view}_';t=r[prefix+'tokens'];p=r[prefix+'pred'];l=r[prefix+'aff_logits'];ps=r[prefix+'shuffle_pred'];ls=r[prefix+'shuffle_aff_logits']
                assert t.shape==(N,3) and np.issubdtype(t.dtype,np.integer) and np.all((0<=t)&(t<16));assert p.shape==ps.shape==(N,6) and l.shape==ls.shape==(N,11) and all(np.isfinite(x).all() for x in (p,l,ps,ls))
                if arm=='silent':assert np.all(t==0) and np.array_equal(p,ps) and np.array_equal(l,ls)
                tokens.append(t);v={}
                for split in np.unique(splits):
                    sel=splits==split
                    v[split]=dict(main=evaluate(p,l,truth,aff,ix,slots,mu,sd,sel),shuffled=evaluate(ps,ls,truth,aff,ix,slots,mu,sd,sel))
                    pr=np.bincount(t[sel].ravel(),minlength=16)/t[sel].size;v[split]['pooled_token_entropy_bits']=float(-np.sum(pr[pr>0]*np.log2(pr[pr>0])))
                delta=((p[cf]-p[base])*sd).reshape(-1,3,2);j=np.arange(len(obj));changed=t[cf]!=t[base];mask=np.arange(3)[None,:]!=obj[:,None]
                v['intervention']=dict(target_delta_mse=float(np.mean((delta[j,obj]-actual[j,obj])**2)),designated_slot_change=float(np.mean(changed[j,obj])),other_slot_change=float(np.mean(changed[mask])))
                d[str(view)]=v
            d['cross_view']={split:float(np.mean(np.all(tokens[0][splits==split]==tokens[1][splits==split],1))) for split in np.unique(splits)}
            if arm in ('learned','raw_pca','silent'):assert np.array_equal(tokens[0],tokens[1])
            report[str(seed)][arm]=d
    med={}
    for arm in cfg['arms']:
        med[arm]={str(v):{k:float(np.median([s[arm][str(v)]['combined']['main'][k] for s in report.values()])) for k in ('mse','reference','affordance')} for v in range(2)}
        med[arm]['agreement']=float(np.median([s[arm]['cross_view']['combined'] for s in report.values()]))
    def improves(x,y):return x['mse']<=.9*y['mse'] and x['reference']>=y['reference']+.05 and x['affordance']>=y['affordance']+.05
    screen={'learned':improves(med['learned']['0'],med['silent']['0']),'pixels':improves(med['pixels']['1'],med['silent']['1']) and improves(med['pixels']['1'],med['shuffled_pixels']['1']) and med['pixels']['agreement']>=.8}
    result=dict(metric_replay='PASS',phase='pilot',models=len(cfg['arms'])*len(cfg['seeds']),arrays=len(r.files),median_combined=med,pilot_screen=screen,per_seed=report,scope='Joint straight-through optimization; no reward-only independence; symbol positions are not guaranteed object-specific; no external replication.')
    (a.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='per_seed'},indent=2))
if __name__=='__main__':main()
