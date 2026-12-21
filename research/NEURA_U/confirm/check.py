from fit import *
from verify import validate_log
import hashlib

def load(s,k):
    path=root/f'{s}-{k}.npz'
    with np.load(path) as a:return dict(a)

def weights(w,stage):
    d={}
    for role in ['sender','receiver']:
        m=Policy(role,71,'3')
        for key,v in m.w.items():
            value=w[role+('_early_' if stage==50 else '_')+key]
            assert value.shape==v.shape and np.isfinite(value).all()
            d[role+'_'+key]=value
    return d

def check(s):
    digests={}
    for k in arms:
        w=load(s,k)
        assert len(w)==15
        for stage in [50,200]:weights(w,stage)
        t,a=inputs(s,k)
        if k=='exposed':paired=t
        if k=='hidden':assert np.array_equal(t,paired)
        log=w['log']
        assert log[:,-2].max()<40
        validate_log(log,t,a,3)
        bad=log.copy()
        bad[-1,-1]^=1
        try:validate_log(bad,t,a,3)
        except AssertionError:pass
        else:raise ValueError('tamper accepted')
        path=root/f'{s}-{k}.npz'
        digests[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    return digests

def freeze():
    seal()
    d={}
    for s in seeds:d.update(check(s))
    assert len(d)==90
    path=root/'models.json'
    if not path.exists():path.write_text(json.dumps(d,indent=2)+'\n')
    assert d==json.loads(path.read_text())
    print('PASS 90 models, both checkpoints, all rewards and tamper controls')

if __name__=='__main__':freeze()
