"""Recompute results, replay interventions, verify accounting."""
from dialogue import *


def audit(log):
    scout,need,query,target,action,win,length,first,priority = log[:,:,:9].transpose(2,0,1)
    assert (np.sort(scout)==I).all() and (scout!=I).all()
    assert (np.sort(priority)==I).all()
    assert ((length==0)==(first==8)).all()
    assert (log[:,:,9:]<=8).all()
    assert ((need[:,:,None]==need[:,None,:])==(target[:,:,None]==target[:,None,:])).all()
    for site in range(4):
        ok = (target==site)&(action==site)
        ranks = np.where(ok,priority,99).argsort(1).argsort(1)
        assert np.array_equal(ok & (ranks<3),(target==site)&(win==1))


def check(seed):
    folder = OUT/str(seed)
    logs = load(folder/'logs.npz')
    d = start(seed)
    saved = load(folder/'learned.npz')
    for key in ('ask','read'):
        assert np.isfinite(saved[key]).all()
        assert (saved[key]!=d[key]).reshape(N,-1).any(1).all()
    d.update(saved)
    assert d['clock']==TRAIN and d['days']==TRAIN+12000
    train = logs['train']
    assert train.shape==(TRAIN,N,13)
    audit(train)
    for mode in MODES:
        log = logs[mode]
        audit(log)
        replay = run({k:v.copy() for k,v in d.items()},seed,TEST,mode)
        np.testing.assert_array_equal(log,replay)
        np.testing.assert_array_equal(log[:,:,8],logs['intact'][:,:,8])
    assert (logs['mute_reply'][:,:,9:]==8).all()
    return {m:metrics(v) for m,v in dict(**logs,first=train[:1000],last=train[-1000:]).items()}


if __name__=='__main__':
    rows = {str(seed):check(seed) for seed in SEEDS}
    means = {k:{m:float(np.mean([row[k][m] for row in rows.values()]))
                for m in ('query','site','harvest','length')} for k in next(iter(rows.values()))}
    print(json.dumps(means,indent=2))
    result = json.dumps(dict(means=means,populations=rows),indent=2)+'\n'
    path = Path('dialogue.json')
    if path.exists():
        assert path.read_text()==result
    else:
        path.write_text(result)
