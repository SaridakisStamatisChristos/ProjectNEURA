"""Mutation tests, independent scalar census and inferential checks."""
from pathlib import Path
import math,gzip,json,sys
import numpy as np
from observer import assess,setup

def read(path):return json.loads(gzip.decompress(path.read_bytes()))

def main(root):
    if not __debug__:raise RuntimeError('Assertions required')
    def reject(g,arm,corrupt):
        raw=read(root/f'Q{g}-9101.gz')
        if arm:raw=raw[arm]
        corrupt(raw)
        try:
            if g:assess(g,9101,arm,raw)
            else:setup(raw)
        except AssertionError:return
        raise AssertionError('corruption accepted')
    reject(0,None,lambda r:r['ring'][0][0].append(0))
    reject(1,'ring',lambda r:r['stages'][0]['events'][0].__setitem__(3,4))
    reject(2,'strict',lambda r:r['stages'][0]['events'][0].__setitem__(6,2))
    reject(3,'teach',lambda r:r['stages'][1]['after'][0].__setitem__(0,4))
    reject(4,'skew',lambda r:r['stages'][2]['born'].pop())
    reject(5,'random',lambda r:r['stages'][3]['events'].pop())
    n=0
    for g in range(1,6):
        for seed in [*range(9101,9106),*range(9111,9131)]:
            data=read(root/f'Q{g}-{seed}.gz')
            scores=json.loads((root/f'Q{g}-{seed}.json').read_text())
            for key,arm in data.items():
                for st,m in zip(arm['stages'],scores[key]['stages']):
                    for phase,name in [('before','initial_matrix'),('after','matrix')]:
                        codes=st[phase]
                        matrix=[[sum(b.index(a[x])==x for x in range(4))/4 for b in codes] for a in codes]
                        assert matrix==m[name]
                        n+=1
                    assert abs(m['accuracy']-(sum(map(sum,matrix))-12)/132)<1e-12
                    assert sum(m['opportunities'])==480
                    assert abs(m['reward']-sum(e[2]==e[5] for e in st['events'])/480)<1e-12
    tests=json.loads((root/'tests.json').read_text())
    rows=json.loads((root/'lineage.json').read_text())
    rng=np.random.default_rng(9190)
    assert len(tests)==5 and len(rows)==6
    for i,t in enumerate(tests,1):
        assert t['gate']==i
        d=[rows[str(i)][str(s)][1] for s in range(9111,9131)]
        assert abs(sum(d)/20-t['mean'])<1e-12
        pos=sum(x>0 for x in d)
        poly=[1]
        for x in d:
            if x:poly=[a+b for a,b in zip([0]+poly,poly+[0])]
        assert t['p']==sum(poly[pos:])/sum(poly)
        boot=np.take(d,rng.integers(20,size=(10000,20))).mean(1)
        assert np.allclose(t['ci'],np.quantile(boot,[.025,.975]),atol=1e-12,rtol=0)
    order=sorted(tests,key=lambda t:t['p'])
    for j,t in enumerate(order):
        adjusted=min(1,max((5-i)*v['p'] for i,v in enumerate(order[:j+1])))
        assert adjusted==t['holm']
        assert t['supported']==(adjusted<=.05 and t['mean']>=.05 and t['ci'][0]>0)
    print('PASS: six corruptions rejected,',n,'matrices checked, five tests replayed')
if __name__=='__main__':main(Path(sys.argv[1]))
