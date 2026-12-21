from tracecheck import *
import math

def analyze(rows):
    assert set(rows)==set(map(str,TEST))
    means={}
    for f in FAMILIES:
        means[f]={}
        for d in ('1','2','3','4'):
            group=[rows[str(s)][f][d] for s in TEST]
            means[f][d]={k:math.fsum(item[k] for item in group)/30 for k in group[0]}
    contrasts={k:[] for k in ('X3','X4','X5','absolute')}
    for s in TEST:
        gains=[];joint=[];effects=[]
        for f in FAMILIES:
            for d in (3,4):
                v=rows[str(s)][f][str(d)]
                gains.append(v['intact']-max(shortcuts(d).values()))
                joint.append(v['joint'])
                effects.append(v['joint']-max(v['random'],v['donor']))
        contrasts['X3'].append(min(gains))
        contrasts['X4'].append(min(effects))
        contrasts['X5'].append(min(gains[2:]))
        contrasts['absolute'].append(min(joint))
    old=json.loads(Path('../NEURA_W/summary.json').read_text())['tests']
    tests={k:dict(p=v['p']) for k,v in old.items()}
    for j,key in enumerate(('X3','X4','X5')):
        x=np.array(contrasts[key])
        wins=int(sum(x>0));n=int(sum(x!=0))
        p=sum(math.comb(n,i) for i in range(wins,n+1))/2**n
        boot=np.random.default_rng(16903+j).choice(x,(10000,30)).mean(1)
        ci=np.percentile(boot,[2.5,97.5]).tolist()
        tests[key]=dict(p=p,wins=wins,ties=30-n,ci=ci,gain=float(x.mean()))
    prev=0
    absolute=float(np.mean(contrasts['absolute']))
    for i,k in enumerate(sorted(tests,key=lambda k:tests[k]['p'])):
        v=tests[k]
        prev=min(1.,max(prev,(11-i)*v['p']))
        v['holm']=prev
        if k.startswith('X'):
            v['passed']=prev<=.05 and v['gain']>=.1 and v['ci'][0]>0 and (k!='X4' or absolute>=.5)
    return dict(means=means,tests=tests,absolute=absolute,controls={str(d):shortcuts(d) for d in [3,4]})

def crosscheck(rows,result):
    values=[v['p'] for v in result['tests'].values()]+[1.]*3
    for j,key in enumerate(('X3','X4','X5')):
        vals=[]
        for s in TEST:
            selected=['links'] if key=='X5' else FAMILIES
            diffs=[]
            for f in selected:
                for d in [3,4]:
                    z=rows[str(s)][f][str(d)]
                    if key=='X4':diffs.extend(z['joint']-z[k] for k in ['donor','random'])
                    else:diffs.extend(z['intact']-v for v in [2**(2-d),(d+1)/2**d])
            vals.append(min(diffs))
        test=result['tests'][key]
        assert abs(test['gain']-math.fsum(vals)/30)<1e-14
        dist=np.array([1.])
        for x in vals:
            if x:dist=np.convolve(dist,[.5,.5])
        p=dist[sum(x>0 for x in vals):].sum()
        assert p==test['p']
        assert test['holm']==min(1.,max(z*sum(q>=z for q in values) for z in values if z<=p))
        ix=np.random.default_rng(16903+j).integers(30,size=(10000,30))
        limits=np.interp([249.975,9749.025],np.arange(10000),np.sort(np.take(vals,ix).sum(1)))/30
        np.testing.assert_allclose(limits,test['ci'],atol=1e-13,rtol=0)

if __name__=='__main__':
    rows=json.load(open('rows.json'))
    result=analyze(rows)
    crosscheck(rows,result)
    p=Path('summary.json')
    if not p.exists():p.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    assert result==json.loads(p.read_text())
    print(result['tests'],result['absolute'])
