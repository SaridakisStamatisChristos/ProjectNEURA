"""Recalculate the original eleven tests and a distinct replication family."""
import json,math
from pathlib import Path
import numpy as np

def read(path):return json.loads(Path(path+'.json').read_text(encoding='utf8'))

def family(arrays,seeds):
    result={}
    for key,vals in arrays.items():
        assert len(vals)==30 and np.isfinite(vals).all()
        wins=sum(int(v>0) for v in vals)
        n=sum(int(v!=0) for v in vals)
        p=sum(math.comb(n,i) for i in range(wins,n+1))/2**n
        boot=np.random.default_rng(seeds[key]).choice(vals,(10000,30)).mean(1)
        low,high=np.quantile(boot,[.025,.975])
        result[key]=dict(mean=math.fsum(vals)/30,wins=wins,ties=30-n,p=p,ci=[float(low),float(high)])
        # Independent sign-tail recurrence and order statistic interpolation.
        dist=[1]
        for _ in range(n):dist=[a+b for a,b in zip([0]+dist,dist+[0])]
        assert sum(dist[wins:])/sum(dist)==p
        samples=np.random.default_rng(seeds[key]).integers(30,size=(10000,30))
        check=np.sort(np.take(vals,samples).sum(1)/30)
        assert np.allclose([low,high],np.interp([249.975,9749.025],np.arange(len(check)),check),rtol=0,atol=1e-12)
    running=0
    ps=[r['p'] for r in result.values()]
    for i,r in enumerate(sorted(result.values(),key=lambda x:x['p'])):
        running=min(1.,max(running,(len(ps)-i)*r['p']))
        assert running==min(1.,max(q*sum(p>=q for p in ps) for q in ps if q<=r['p']))
        r['holm']=running
        r['pass']=running<=.05 and r['mean']>=.10 and r['ci'][0]>0
    return result

def original():
    u=[read('../NEURA_U/series/data/'+str(s)+'-row') for s in range(14101,14131)]
    w=list(read('../NEURA_W/rows').values())
    x=list(read('../NEURA_X/rows').values())
    d=read('../NEURA_Y/dialogue')
    c=read('../NEURA_Y/culture')
    values={
        'U3':[r['f_3']-max(r['f_silent'],r['f_shuffle']) for r in u],
        'V1':[r['v_3']-max(.5,*(r['v_'+k] for k in ('silent','flat','frequency','near','shuffle'))) for r in u],
        'V3':[r['edit']-max(r['noise'],r['other']) for r in u],
        'W2':[r['accuracy']-max(r['bag'],.5) for r in w],
        'W3':[r['edit']-max(r['random'],r['back']) for r in w],
        'Y2':[r['talk_hidden']-max(.8125,r['one_hidden'],r['dummy_hidden'],r['replay_hidden']) for r in d],
        'Y3':[(r['hidden_loss_count']-r['clear_loss_count'])/3072 for r in d],
        'Y4':[r['stable']-max(r['shuffle'],r['reset']) for r in c]}
    for k in ['X3','X4','X5']:
        values[k]=[]
        for r in x:
            gains=[]
            for name in (['links'] if k=='X5' else ['boxes','links']):
                for depth in (3,4):
                    v=r[name][str(depth)]
                    gains.append(v['joint']-max(v['random'],v['donor']) if k=='X4' else
                                 v['intact']-max(4,depth+1)/2**depth)
            values[k].append(min(gains))
    seeds=dict(U3=14901,V1=14902,V3=14903,W2=15902,W3=15903,X3=16903,X4=16904,X5=16905,Y2=17902,Y3=17903,Y4=17904)
    tests=family(values,seeds)
    for k,absolute in [('V3',np.mean([r['edit'] for r in u])),('W3',np.mean([r['edit'] for r in w])),
                       ('X4',np.mean([min(r[f][d]['joint'] for f in ('boxes','links') for d in ('3','4')) for r in x]))]:
        tests[k]['pass'] &= bool(absolute>=.5)
    final=read('../NEURA_Y/summary')['tests']
    for k,v in tests.items():
        source=read('../NEURA_U/series/data/summary' if k[0] in 'UV' else '../NEURA_'+k[0]+'/summary')['tests'][k]
        assert abs(v['mean']-source.get('mean',source.get('gain')))<1e-12,k
        assert np.allclose(v['ci'],source.get('ci',source.get('interval')),rtol=0,atol=1e-12),k
        assert v['holm']==final[k]['holm'] and v['p']==final[k]['p'],k
    assert {k for k in tests if tests[k]['pass']}=={'U3','W3','Y3'}
    return tests

def replication():
    rows=read('results')
    assert [r['seed'] for r in rows]==list(range(20101,20131))
    for r in rows:
        assert r['U3']==min(r['f_3']-r['f_'+k] for k in ['silent','3_shuffle'])
        assert r['V1']==min(r['v_3']-r['v_'+k] for k in ['attribute','flat','silent','3_shuffle','near','frequency'])
        for arm in ['flat','3','skew','binary','half']:
            assert r['gain_'+arm]==r['f_'+arm]-max(r['f_silent'],r['f_'+arm+'_shuffle'])
    test=family({k:[r[k] for r in rows] for k in ('U3','V1')},dict(U3=20901,V1=20902))
    return dict(tests=test,means={k:math.fsum(r[k] for r in rows)/30 for k in rows[0] if k!='seed'},
                original=original(),below_threshold={a:sum(r['gain_'+a]<.1 for r in rows) for a in ('3','binary','flat','skew','half')})

if __name__=='__main__':
    report=replication()
    dest=Path('summary.json')
    if not dest.exists():dest.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    assert report==read('summary')
    print(report['tests'],report['means'],report['below_threshold'])
