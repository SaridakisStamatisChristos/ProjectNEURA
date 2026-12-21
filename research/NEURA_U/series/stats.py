import math,json,sys
import numpy as np
from pathlib import Path

def summarize(rows):
    assert len(rows)==30
    means={k:np.mean([r[k] for r in rows],axis=0).tolist() for k in rows[0]}
    tests={}
    for i,k in enumerate(['U3','V1','V3']):
        x=np.array([r[k] for r in rows])
        n=int(np.count_nonzero(x))
        wins=int(sum(x>0))
        p=sum(math.comb(n,j) for j in range(wins,n+1))/2**n
        boot=np.random.default_rng(14901+i).choice(x,(10000,30)).mean(1)
        ci=np.percentile(boot,[2.5,97.5]).tolist()
        tests[k]=dict(mean=means[k],interval=ci,wins=wins,n=n,p=p)
    adj=0
    for i,k in enumerate(sorted(tests,key=lambda k:tests[k]['p'])):
        v=tests[k]
        adj=min(1.,max(adj,(11-i)*v['p']))
        v['holm']=adj
        v['provisional']=adj<=.05 and v['mean']>=.1 and v['interval'][0]>0 and (k!='V3' or means['edit']>=.5)
    return dict(means=means,tests=tests)

def independently_check(rows,result):
    tests=result['tests']
    pvalues={}
    for i,k in enumerate(['U3','V1','V3']):
        vals=[]
        for r in rows:
            vals.append([min(r['f_3']-r['f_'+v] for v in ['silent','shuffle']),
                         min([r['v_3']-.5]+[r['v_3']-r['v_'+v] for v in ['silent','shuffle','flat','near','frequency']]),
                         min(r['edit']-r[v] for v in ['noise','other'])][i])
        poly=[1]
        for x in vals:
            if x:poly=[a+b for a,b in zip(poly+[0],[0]+poly)]
        pvalues[k]=sum(poly[sum(v>0 for v in vals):])/sum(poly)
        v=tests[k]
        assert pvalues[k]==v['p'] and abs(math.fsum(vals)/30-v['mean'])<1e-12
        rng=np.random.default_rng(14901+i)
        sorted_means=np.sort(np.take(vals,rng.integers(30,size=(10000,30))).mean(1))
        assert np.allclose(v['interval'],np.interp([249.975,9749.025],np.arange(10000),sorted_means))
    for k,p in pvalues.items():
        adjusted=max((11-sum(w<z for w in pvalues.values()))*z for z in pvalues.values() if z<=p)
        assert tests[k]['holm']==min(1,adjusted)

if __name__=='__main__':
    root=Path(sys.argv[1])
    rows=[json.loads((root/f'{s}-row.json').read_text()) for s in range(14101,14131)]
    result=summarize(rows)
    independently_check(rows,result)
    data=json.dumps(result,indent=2)+'\n'
    if '--record' in sys.argv:(root/'summary.json').write_text(data)
    else:assert (root/'summary.json').read_text()==data
    print(result['tests'])
