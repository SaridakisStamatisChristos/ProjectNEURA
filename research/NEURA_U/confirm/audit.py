"""Recompute the two tests from integer counts and binomial probabilities."""
from stats import root,seeds,np,json

def audit():
    rows=json.loads((root/'rows.json').read_text())
    summary=json.loads((root/'summary.json').read_text())
    pvals={}
    for i,stage in enumerate(('50','200')):
        test=summary['tests'][stage]
        d=[round(1024*(rows[str(s)][f'hidden_{stage}_v_base']-rows[str(s)][f'exposed_{stage}_v_base'])) for s in seeds]
        assert test['gain']==sum(d)/30720
        assert test['wins']==sum(x>0 for x in d) and test['ties']==d.count(0)
        prob=[1.]
        for value in d:
            if value:prob=[(a+b)/2 for a,b in zip(prob+[0],[0]+prob)]
        pvals[stage]=sum(prob[test['wins']:])
        assert test['p']==pvals[stage]
        rng=np.random.default_rng(14491+i)
        values=np.take(d,rng.integers(30,size=(10000,30))).sum(1)
        ci=np.interp([249.975,9749.025],np.arange(10000),np.sort(values))/30720
        np.testing.assert_allclose(ci,test['ci'],atol=1e-14,rtol=0)
    for k,p in pvals.items():
        a=min(1.,max(2*min(pvals.values()),p))
        t=summary['tests'][k]
        assert t['holm']==a and t['passed']==(t['gain']>=.1 and t['ci'][0]>0 and a<=.05)
    print('PASS integer counts, intervals, exact signs, Holm and decisions')

if __name__=='__main__':audit()
