import json, math, sys
from pathlib import Path
import numpy as np
assert __debug__
def verify(d):
    assert list(map(int,d['correct']))==list(range(12111,12131))
    arr=np.array(list(d['correct'].values()))
    assert arr.shape==(20,20,3) and arr.dtype.kind=='i' and arr.min()>=0 and arr.max()<=256
    scores=arr.sum(1)/5120
    assert np.allclose(scores.mean(0),d['summary']['accuracy'],atol=1e-14,rtol=0)
    rng=np.random.default_rng(12300)
    tests=d['summary']['tests']
    for v,t in zip([scores[:,0]-.125,scores[:,1]-scores[:,2]],tests,strict=True):
        poly=[1]
        for x in v:
            if x:poly=[a+b for a,b in zip(poly+[0],[0]+poly)]
        w=sum(v>0)
        assert t['wins']==w and t['n']==len(poly)-1 and sum(poly[w:])/sum(poly)==t['p']
        assert abs(sum(v)/20-t['mean'])<1e-14
        ci=np.percentile(v[rng.integers(20,size=(10000,20))].mean(1),[2.5,97.5])
        assert np.allclose(ci,t['ci'],atol=1e-14,rtol=0)
    lo,hi=sorted(tests,key=lambda t:t['p'])
    assert lo['holm']==min(1,2*lo['p']) and hi['holm']==max(lo['holm'],hi['p'])
    for t in tests:assert t['passed']==(t['mean']>=.05 and t['ci'][0]>0 and t['holm']<=.05)
d=json.loads(Path('confirm.json').read_text())
verify(d)
d['correct']['12111'][0][0]+=1
try:verify(d)
except AssertionError:print('altered observation rejected')
else:raise AssertionError
