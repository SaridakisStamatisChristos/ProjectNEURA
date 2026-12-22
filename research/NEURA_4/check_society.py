"""Audit harvest accounting, state persistence and matched interventions."""
import json
from pathlib import Path
import numpy as np
from society import ROOT,SEEDS,MODES,TRAIN,TEST,I,N,load,fresh,run,metrics

NETWORK = ('S','L','site','token','speak','move')


def audit(log):
    scout,need,site = log[:,:,:3].transpose(2,0,1)
    msg = log[:,:,3:7]
    action,win,priority = log[:,:,7:10].transpose(2,0,1)
    assert (np.sort(scout)==I).all() and (scout!=I).all()
    assert (np.sort(priority)==I).all()
    assert np.array_equal(need[:,:,None]==need[:,None,:],site[:,:,None]==site[:,None,:])
    assert (msg<=8).all() and not ((msg[:,:,:-1]==8)&(msg[:,:,1:]<8)).any()
    assert max(site.max(),need.max(),action.max())<4
    for j in range(4):
        eligible = (site==j)&(action==j)
        order = np.where(eligible,priority,99).argsort(1)
        expected = eligible & (order.argsort(1)<3)
        assert np.array_equal(expected,win.astype(bool)&(site==j))


def check(seed):
    folder = ROOT/str(seed)
    d = load(folder/'world.npz')
    init = fresh(seed)
    train = np.load(folder/'train.npy')
    assert train.shape==(TRAIN,N,11) and d['days']==TRAIN
    audit(train)
    assert sum(d[k][0].size for k in NETWORK)==543744
    for k in NETWORK:
        assert np.isfinite(d[k]).all()
        assert (d[k]!=init[k]).reshape(N,-1).any(1).all()
    for t in range(TRAIN-64,TRAIN):
        assert np.array_equal(d['memory'][:,t%64],train[t,:,:10])
    reserves = init['reserve']
    for day in train:
        assert np.array_equal(day[:,1],(reserves/init['drain']).argmin(1))
        reserves = np.maximum(0,reserves-init['drain'])
        reserves[I,day[:,1]] += day[:,8]
        assert np.array_equal(day[:,10],(reserves==0).any(1))
    np.testing.assert_array_equal(reserves,d['reserve'])
    logs = load(folder/'tests.npz')
    stats = json.loads((folder/'scores.json').read_text())
    for k in MODES:
        assert len(logs[k])==TEST
        audit(logs[k])
        assert metrics(logs[k])==stats[k]
    assert (logs['silent'][:,:,3:7]==8).all()
    assert np.array_equal(logs['silent'][0,:,:3],logs['intact'][0,:,:3])
    assert np.array_equal(logs['scrambled'][0,:,:3],logs['intact'][0,:,:3])
    # Restoring a saved society and resuming learning must preserve its trajectory.
    r = np.random.default_rng([seed,33])
    first = run(d,r,8,learning=True)
    split = load(folder/'world.npz')
    r = np.random.default_rng([seed,33])
    left = run(split,r,3,learning=True)
    right = run(split,r,5,learning=True)
    assert np.array_equal(first,np.concatenate([left,right]))
    for k,v in d.items():
        assert np.array_equal(v,split[k])
    return stats


if __name__=='__main__':
    rows = {str(s):check(s) for s in SEEDS}
    summary = {k:{m:float(np.mean([r[k][m] for r in rows.values()])) for m in rows['40701'][k]
                  if m!='per_agent'} for k in rows['40701']}
    print(json.dumps(summary,indent=2))
    content = json.dumps(dict(means=summary,populations=rows),indent=2)+'\n'
    path = Path('society.json')
    if path.exists():
        assert path.read_text()==content
    else:
        path.write_text(content)
