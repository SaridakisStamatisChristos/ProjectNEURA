import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def sha(a):
    return hashlib.sha256(a.dtype.str.encode()+json.dumps(list(a.shape),separators=(',',':')).encode()+a.tobytes(order='C')).hexdigest()
def standard(x,tr):
    return (x-x[tr].mean(0))/np.maximum(x[tr].std(0),1e-10)
def pca(x,tr,d):
    c=x[tr].mean(0); b=np.linalg.svd(x[tr]-c,full_matrices=False)[2][:d].T
    return c,b
def permute(splits,rng):
    ix=np.arange(len(splits))
    for split in np.unique(splits):
        i=np.flatnonzero(splits==split); j=rng.permutation(i); ix[j]=np.roll(j,1)
    assert np.all(ix!=np.arange(len(ix))) and np.array_equal(splits[ix],splits)
    return ix
def reference(splits,seed):
    rng=np.random.default_rng(seed+30000); idx=np.empty((len(splits),4),int); slots=rng.integers(4,size=len(splits))
    for split in np.unique(splits):
        i=np.flatnonzero(splits==split)
        for t in range(4):idx[i,(slots[i]+t)%4]=np.roll(i,-t)
    return idx,slots
def fit(features,ctx,y,aff,idx,slots,tr,seed,silent,steps,lr,shuffles):
    torch.manual_seed(seed); sender=nn.Sequential(nn.Linear(9,64),nn.Tanh(),nn.Linear(64,48))
    torch.manual_seed(seed+10000); receiver=nn.Sequential(nn.Linear(63,64),nn.Tanh(),nn.Linear(64,17))
    opt=torch.optim.Adam(list(sender.parameters())+list(receiver.parameters()),lr=lr)
    xt=torch.tensor(features,dtype=torch.float32); ct=torch.tensor(ctx,dtype=torch.float32); yt=torch.tensor(y,dtype=torch.float32); at=torch.tensor(aff); candidates=yt[idx]; st=torch.tensor(slots); it=torch.tensor(tr)
    def wire(x):
        p=sender(x).reshape(-1,3,16).softmax(-1)
        if silent:return F.one_hot(torch.zeros_like(p.argmax(-1)),16).float()
        h=F.one_hot(p.argmax(-1),16).float()
        return h+(p-p.detach())
    def decode(w,c):
        z=receiver(torch.cat((w.reshape(-1,48),c),1)); return z[:,:6],z[:,6:]
    def ref(p,c):
        return -(p[:,None,:]-c).square().mean(-1)
    groups=(3,2,2,2,2)
    for _ in range(steps):
        p,l=decode(wire(xt[it,0]),ct[it]); loss=F.mse_loss(p,yt[it])+.25*F.cross_entropy(ref(p,candidates[it]),st[it])+.25*sum(F.cross_entropy(v,at[it,j]) for j,v in enumerate(l.split(groups,1)))/5
        opt.zero_grad();loss.backward();opt.step()
    out={}; 
    with torch.no_grad():
        for view in range(2):
            w=wire(xt[:,view]); p,l=decode(w,ct); ps,ls=decode(w[shuffles[view]],ct)
            for name,v in [('tokens',w.argmax(-1)),('pred',p),('aff_logits',l),('shuffle_pred',ps),('shuffle_aff_logits',ls)]:out[f'v{view}_{name}']=v.numpy()
    for name,model in [('sender',sender),('receiver',receiver)]:
        for key,v in model.state_dict().items():out[name+'_'+key]=v.detach().numpy().copy()
    out['features']=features.astype(np.float32)
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--o1',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);cfg=json.loads(a.protocol.read_text());o=dict(np.load(a.data/'observations.npz',allow_pickle=False));u=dict(np.load(a.data/'outcomes.npz',allow_pickle=False));m=json.loads((a.data/'metadata.json').read_text());o1=np.load(a.o1/'primary/raw.npz',allow_pickle=False);splits=np.array([r['split'] for r in m['records']]);tr=np.flatnonzero(splits=='train');n=len(tr);assert n==512
    k=o['kinematics'];ac=o['actions'];q=o['query_actions'];N=len(k);truth=u['query_kinematics'][...,2:].reshape(N,6);aff=u['affordance_outcomes'];mu=truth[tr].mean(0);sd=np.maximum(truth[tr].std(0),1e-10);y=(truth-mu)/sd;ctx=standard(np.concatenate((k[:,-1,:,2:],q),-1).reshape(N,15),tr)
    raw=np.concatenate((k.transpose(0,2,1,3).reshape(-1,16),ac.transpose(0,2,1,3).reshape(-1,9)),1);objtr=np.flatnonzero(np.repeat(splits=='train',3));raw=standard(raw,objtr);c,b=pca(raw,objtr,3);raw=((raw-c)@b).reshape(N,9);raw=standard(raw,tr)
    pixels=o['pixels'].reshape(N,2,4,8,4,8,4,3).mean((4,6)).reshape(N,2,-1)/255.;c,b=pca(pixels[:,0],tr,9);pix=(pixels-c)@b;pm=pix[tr,0].mean(0);pd=np.maximum(pix[tr,0].std(0),1e-10);pix=(pix-pm)/pd
    arrays=dict(truth=truth,aff=aff,splits=splits,mu=mu,sd=sd,ctx=ctx.astype(np.float32),pairs=np.array([[z['base'],z['counterfactual'],z['object'],z['factor']] for z in m['pairs']]))
    for seed,feature_seed in zip(cfg['seeds'],cfg['o1_feature_seeds'],strict=True):
        idx,slots=reference(splits,seed);rng=np.random.default_rng(seed+40000);shuffles=np.stack([permute(splits,rng),permute(splits,rng)]);nuisance=np.stack([permute(splits,rng),permute(splits,rng)]);arrays[f'{seed}_idx']=idx;arrays[f'{seed}_slots']=slots;arrays[f'{seed}_wire_shuffle']=shuffles;arrays[f'{seed}_nuisance_shuffle']=nuisance
        z=standard(o1[f'learned_{feature_seed}_z'].reshape(N,9),tr);arms={'learned':np.repeat(z[:,None],2,axis=1),'raw_pca':np.repeat(raw[:,None],2,axis=1),'pixels':pix,'shuffled_pixels':np.stack([pix[nuisance[v],v] for v in range(2)],1),'silent':np.zeros((N,2,9))}
        for arm in cfg['arms']:
            result=fit(arms[arm],ctx,y,aff,idx,slots,tr,seed,arm=='silent',cfg['training']['steps'],cfg['training']['lr'],shuffles)
            if seed==cfg['seeds'][0] and arm in ('learned','pixels'):
                yp=y.copy(); ap=aff.copy(); test=splits!='train';yp[test]=np.nan;ap[test]=-999
                poison=fit(arms[arm],ctx,yp,ap,idx,slots,tr,seed,False,cfg['training']['steps'],cfg['training']['lr'],shuffles)
                assert set(poison)==set(result) and all(np.array_equal(poison[k],result[k]) for k in result),arm
                arrays[f'{seed}_{arm}_poison_pass']=np.array(True)
            arrays.update({f'{seed}_{arm}_{key}':val for key,val in result.items()})
    assert all(np.isfinite(v).all() for k,v in arrays.items() if k!='splits')
    np.savez_compressed(a.out/'raw.npz',**arrays);(a.out/'manifest.json').write_text(json.dumps({k:sha(v) for k,v in arrays.items()},indent=2)+'\n')
if __name__=='__main__':main()
