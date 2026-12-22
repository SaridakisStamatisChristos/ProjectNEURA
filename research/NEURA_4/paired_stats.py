import math,json
import numpy as np
from pathlib import Path

def analyze(rows):
    results={}
    for arm in ['partial','exact']:
        group=[p[arm] for p in rows]
        assert [r['seed'] for r in group]==list(range(40201,40231))
        for r in group:
            assert r['audit_counts'][0]==r['held_exact']*1024
            assert r['pass']==(min(r['gains'])>=.10)
            assert r['perfect']<=r['positive']<=100000
        summary={k:math.fsum(r[k] for r in group)/30 for k in group[0]
                 if k not in ('seed','pass','audit_counts','gains','per_property')}
        summary['counts']=np.sum([r['audit_counts'] for r in group],axis=0).tolist()
        summary['screens']=(np.array([r['gains'] for r in group])>=.10).sum(0).tolist()
        summary['passed']=sum(r['pass'] for r in group)
        summary['perfect_range']=[min(r['perfect'] for r in group),max(r['perfect'] for r in group)]
        summary['exact_range']=[min(r['held_exact'] for r in group),max(r['held_exact'] for r in group)]
        results[arm]=summary
    x=np.array([p['partial']['held_exact']-p['exact']['held_exact'] for p in rows])
    wins=int((x>0).sum())
    n=int(np.count_nonzero(x))
    p=min(1.,2*sum(math.comb(n,i) for i in range(min(wins,n-wins)+1))/2**n)
    draws=np.random.default_rng(40901).choice(x,(10000,30)).mean(1)
    ci=np.percentile(draws,[2.5,97.5])
    indices=np.random.default_rng(40901).integers(30,size=(10000,30))
    ordered=np.sort(x[indices].sum(1)/30)
    assert np.allclose(ci,np.interp([249.975,9749.025],np.arange(10000),ordered),rtol=0,atol=1e-12)
    assert abs(x.mean()-(results['partial']['held_exact']-results['exact']['held_exact']))<1e-12
    results['primary']=dict(mean=float(x.mean()),ci=ci.tolist(),wins=wins,ties=30-n,p=p,
                            passed=bool(ci[0]>0 and p<.05 and x.mean()>=.10))
    return results

if __name__=='__main__':
    data=analyze(json.loads(Path('paired.json').read_text()))
    out=Path('comparison.json')
    if not out.exists():out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert json.loads(out.read_text())==data
    print(json.dumps(data))
