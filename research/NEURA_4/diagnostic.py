"""Measure the effect of replacing an outcome with a neutral input."""
from reciprocity import *
import json

rows={}
for arm in ARMS:
    samples=[]
    for seed in SEEDS:
        folder=ROOT/f'{seed}-{arm}'
        state=load(folder/'state.npz')
        log=load(folder/'logs.npz')['free']
        day,c=np.where((log[:,:,7]==1)&(log[:,:,3]<3)&(log[:,:,17]!=0))
        v=log[day,c]
        s=v[:,4].astype(int)
        t=v[:,3].astype(int)
        z=state['reply'][s,t]
        a=(np.exp(z[:,:4])*(np.arange(4)>t[:,None])).sum(1)
        prior=v[:,18]-.25*v[:,17]
        out=[]
        for sign in (-1,0,1):
            decline=z[:,4]+state['identity'][s,c]+state['social'][s,0]*sign
            decline+=state['social'][s,1]*(prior+.25*sign)
            out.append(a/(a+np.exp(decline)))
        samples.append(np.array(out))
    p=np.concatenate(samples,axis=1).mean(1)
    rows[arm]=dict(zip(('miss','neutral','help'),p.tolist()))
print(rows)
Path('diagnostic.json').write_text(json.dumps(rows,indent=2)+'\n')
