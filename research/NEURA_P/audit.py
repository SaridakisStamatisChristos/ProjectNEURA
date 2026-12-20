"""Independent inference check and rejection tests on corrupted observer data."""
import gzip,json,sys,math,itertools
from pathlib import Path
import numpy as np
import check

def audit(root):
    def load(g):return json.loads(gzip.decompress((root/f'P{g}-8101.json.gz').read_bytes()))
    def reject(g,mutate):
        record=load(g)
        mutate(record)
        try:check.check(g,8101,record,load(0))
        except AssertionError:return
        raise AssertionError('accepted corrupted trace')
    reject(0,lambda x:x[0]['phases'][0]['test'][0].__setitem__(1,x[0]['phases'][0]['train'][0][1]))
    reject(1,lambda x:x['fixed4_0'][0]['test'][0].__setitem__(1,4))
    reject(2,lambda x:x['adaptive8_2'][1]['train'].pop())
    reject(3,lambda x:x[1]['trials']['structured'][1].__setitem__(0,17))
    reject(4,lambda x:x['modes']['strict'][0][-1].append(2))
    reject(5,lambda x:x['adaptive8_0'][3]['metrics'].__setitem__('accuracy',1))
    lineage=json.loads((root/'lineage.json').read_text())
    tests=json.loads((root/'tests.json').read_text())
    assert len(tests)==5 and len(lineage)==6
    rng=np.random.default_rng(8190)
    for i,t in enumerate(tests,1):
        assert t['gate']==i
        values=[lineage[str(i)][str(s)][1] for s in range(8111,8131)]
        nonzero=[v for v in values if v]
        w=sum(v>0 for v in values)
        # Exact right tail via coefficients of the binomial polynomial.
        c=[1]
        for _ in nonzero:c=[a+b for a,b in zip(c+[0],[0]+c)]
        assert t['p']==sum(c[w:])/sum(c)
        assert abs(sum(values)/20-t['mean'])<1e-12
        bootstrap=np.take(values,rng.integers(20,size=(10000,20))).mean(1)
        assert np.allclose(t['ci'],np.quantile(bootstrap,[.025,.975]),rtol=0,atol=1e-12)
    ordered=sorted(tests,key=lambda t:t['p'])
    for j,t in enumerate(ordered):
        adjusted=min(1,max((5-i)*v['p'] for i,v in enumerate(ordered[:j+1])))
        assert adjusted==t['holm']
        assert t['supported']==(adjusted<=.05 and t['mean']>=.05 and t['ci'][0]>0)
    print('PASS: six corruptions rejected and five tests replayed')
if __name__=='__main__':audit(Path(sys.argv[1]))
