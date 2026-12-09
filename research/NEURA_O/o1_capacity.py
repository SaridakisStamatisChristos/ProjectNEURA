"""Post-primary trainable-parameter sensitivity. Original O1 is immutable."""
import time
import numpy as np
import torch
from torch import nn
import o1_predict as primary

def fit(x,ctx,y,oracle,tr,arm,seed):
    torch.manual_seed(seed);enc=nn.Sequential(nn.Linear(25,32),nn.Tanh(),nn.Linear(32,3),nn.Tanh());torch.manual_seed(seed+10000);dec=nn.Sequential(nn.Linear(8,116),nn.Tanh(),nn.Linear(116,2))
    xt,ct,yt,ot=[torch.tensor(v,dtype=torch.float32) for v in (x,ctx,y,oracle)];it=torch.from_numpy(tr);params=list(dec.parameters());assert sum(t.numel() for t in params)==1278
    if arm=='opaque':
        with torch.no_grad():fixed=enc(xt)
    elif arm=='raw':fixed=torch.tensor(x@np.linalg.svd(x[tr],full_matrices=False)[2][:3].T,dtype=torch.float32)
    elif arm=='supervised':fixed=ot
    else:raise ValueError(arm)
    opt=torch.optim.Adam(params,lr=.003);start=time.perf_counter()
    for _ in range(400):
        p=dec(torch.cat((fixed[it],ct[it]),1));loss=(p-yt[it]).square().mean();opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():p=dec(torch.cat((fixed,ct),1))
    return p.numpy(),fixed.numpy(),dict(seconds=time.perf_counter()-start,trainable_parameters=sum(t.numel() for t in params),encoder_parameters=931 if arm=='opaque' else (75 if arm=='raw' else 0),dimension=3,bits_float32=96)

if __name__=='__main__':
    primary.ARMS=('opaque','raw','supervised');primary.fit=fit;primary.main()
