import argparse,hashlib,json,time,platform
from pathlib import Path
import numpy as np
import torch
from torch import nn
SEEDS=(7101,7102,7103,7104,7105)
ARMS=('learned','opaque','raw','supervised','raw_full')
def sha(a):return hashlib.sha256(a.dtype.str.encode()+json.dumps(list(a.shape),separators=(',',':')).encode()+a.tobytes(order='C')).hexdigest()
def standard(x,tr):return (x-x[tr].mean(0))/np.maximum(x[tr].std(0),1e-10)
def analytic(k,a,q):
    v0,v1,v2,v3=(k[:,i,:,2:] for i in range(4));d=1-(v2*v1).sum(-1)/(v1*v1).sum(-1);f=a[:,0,:,:2];inv=(f*(v1-(1-d[...,None])*v0)).sum(-1)/(f*f).sum(-1);p=(v3[...,0]-(1-d)*v2[...,0])/a[:,2,:,2];pred=(1-d[...,None])*v3+inv[...,None]*q[...,:2];pred[...,0]+=p*q[...,2];return pred
def fit(x,ctx,y,oracle,tr,arm,seed):
    torch.manual_seed(seed);enc=nn.Sequential(nn.Linear(25,32),nn.Tanh(),nn.Linear(32,3),nn.Tanh());torch.manual_seed(seed+10000);dec=nn.Sequential(nn.Linear((25 if arm=='raw_full' else 3)+5,32),nn.Tanh(),nn.Linear(32,2))
    xt,ct,yt,ot=[torch.tensor(v,dtype=torch.float32) for v in (x,ctx,y,oracle)];it=torch.from_numpy(tr);params=list(dec.parameters())
    if arm=='learned':params+=list(enc.parameters());fixed=None
    elif arm=='opaque':
        with torch.no_grad():fixed=enc(xt)
    elif arm=='raw':fixed=torch.tensor(x@np.linalg.svd(x[tr],full_matrices=False)[2][:3].T,dtype=torch.float32)
    elif arm=='supervised':fixed=ot
    else:fixed=xt
    opt=torch.optim.Adam(params,lr=.003);start=time.perf_counter()
    for _ in range(400):
        z=enc(xt[it]) if arm=='learned' else fixed[it];p=dec(torch.cat((z,ct[it]),1));loss=(p-yt[it]).square().mean();opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():z=enc(xt) if arm=='learned' else fixed;p=dec(torch.cat((z,ct),1))
    return p.numpy(),z.numpy(),dict(seconds=time.perf_counter()-start,trainable_parameters=sum(t.numel() for t in params),encoder_parameters=sum(t.numel() for t in enc.parameters()) if arm in ('learned','opaque') else (75 if arm=='raw' else 0),dimension=z.shape[1],bits_float32=32*z.shape[1])
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    groups=[dict(np.load(args.data/(s+'.npz'),allow_pickle=False)) for s in ('observations','outcomes','observer_truth')];expected=json.loads((args.data/'generation_summary.json').read_text())['logical_array_sha256'];assert all({k:sha(v) for k,v in g.items()}==expected[s] for s,g in zip(('observations','outcomes','observer_truth'),groups));o,u,t=groups;m=json.loads((args.data/'metadata.json').read_text());k=o['kinematics'];a=o['actions'];q=o['query_actions'];n=len(k);truth=u['query_kinematics'][...,2:];fac=t['factors'].reshape(-1,3);splits=np.array([r['split'] for r in m['records']]);tr=np.flatnonzero(np.repeat(splits=='train',3));assert len(tr)==1536
    x=standard(np.concatenate((k.transpose(0,2,1,3).reshape(-1,16),a.transpose(0,2,1,3).reshape(-1,9)),1),tr);ctx=standard(np.concatenate((k[:,-1,:,2:],q),-1).reshape(-1,5),tr);yy=truth.reshape(-1,2);scale=np.maximum(yy[tr].std(0),1e-10);mean=yy[tr].mean(0);yt=(yy-mean)/scale;oracle=standard(fac,tr)
    arrays=dict(truth=truth,factors=fac.reshape(n,3,3),splits=splits,pairs=np.array([[p['base'],p['counterfactual'],p['object'],p['factor']] for p in m['pairs']]),analytic=analytic(k,a,q),persistence=k[:,-1,:,2:]);assert np.mean((arrays['analytic']-truth)**2)<1e-12;metadata={}
    for seed in SEEDS:
        for arm in ARMS:
            name=f'{arm}_{seed}';pred,z,info=fit(x,ctx,yt,oracle,tr,arm,seed);d=np.column_stack((np.ones(len(z)),z.astype(np.float64)));pen=np.eye(d.shape[1])*1e-3;pen[0,0]=0;coef=np.linalg.solve(d[tr].T@d[tr]+pen,d[tr].T@fac[tr]);arrays[name]=(pred*scale+mean).reshape(n,3,2);arrays[name+'_z']=z.reshape(n,3,-1);arrays[name+'_probe']=(d@coef).reshape(n,3,3);arrays[name+'_coef']=coef;metadata[name]=info
    assert all(np.isfinite(v).all() for k,v in arrays.items() if k!='splits');np.savez_compressed(args.out/'raw.npz',**arrays);(args.out/'runtime.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,seeds=SEEDS,arms=ARMS,metadata=metadata,array_hashes={k:sha(v) for k,v in arrays.items()}),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
