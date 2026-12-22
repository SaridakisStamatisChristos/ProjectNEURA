"""Exploratory follow-up after the primary analysis. Switch listener feedback only."""
from matched import *
from measure import score, checklog

def cross(s):
    f,x=split(s)
    idx=rng(s,8).integers(len(f),size=10000)
    out={}
    for arm in ARMS:
        with np.load(BASE/arm/f'{s}.npz') as ar:A=ar['A']
        listener=Agent(s,7)
        book=greedy(f,A)[idx]
        log=play(f[idx],None,listener,book,exact=arm=='partial')
        checklog(log,f[idx])
        with np.load(BASE/arm/f'{s}-test.npz') as prev:
            assert np.array_equal(log[:,:8],prev['new_log'][:,:8])
            assert np.array_equal(log[:32],prev['new_log'][:32])
        w=listener.w['W']
        save(BASE/arm/f'{s}-cross.npz',dict(log=log,w=w))
        score(out,arm,greedy(greedy(x,A),w),x)
    return out

if __name__=='__main__':
    rows=[cross(s) for s in PAIRS]
    record(Path('crossover.json'),rows)
    print({k:np.mean([r[k] for r in rows]) for k in rows[0]})
