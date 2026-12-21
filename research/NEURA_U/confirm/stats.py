from pathlib import Path
import numpy as np,json,math,sys
root=Path('confirm/data')
arms=('exposed','hidden','regular')
seeds=range(14401,14431)

def score(s):
    out={}
    with np.load(root/f'{s}-eval.npz') as data:
        for k in arms:
            kind='regular' if k=='regular' else 'hidden'
            for phase in ('v','f'):
                t=data[f'{kind}_{phase}_target']
                a=data[f'{kind}_{phase}_tray']
                assert len(t)==(1024 if phase=='v' else 2560)
                correct=(a==t[:,None]).argmax(1)
                for stage in (50,200):
                    prefix=f'{k}_{stage}_{phase}_'
                    m=data[prefix+'base'][:,:3]
                    for name in ('base','layout','lighting','texture','shuffle','constant'):
                        key=prefix+name
                        z=data[key]
                        assert z.shape==(len(t),4) and z[:,:3].max()<4 and z[:,3].max()<40
                        if name=='constant':assert not z[:,:3].any()
                        if name=='shuffle':assert sorted(map(bytes,z[:,:3]))==sorted(map(bytes,m))
                        action=39-z[:,3] if name=='layout' else z[:,3]
                        hits=int((action==correct).sum())
                        assert hits==sum(int(row[j])==int(u) for row,j,u in zip(a,action,t))
                        out[key]=hits/len(t)
    return out

def analyze(rows):
    assert set(rows)==set(map(str,seeds))
    means={k:math.fsum(r[k] for r in rows.values())/30 for k in rows['14401']}
    tests={}
    for i,stage in enumerate([50,200]):
        h=f'hidden_{stage}_v_base'
        e=f'exposed_{stage}_v_base'
        x=np.array([rows[str(s)][h]-rows[str(s)][e] for s in seeds])
        wins=int(sum(x>0))
        n=int(sum(x!=0))
        p=sum(math.comb(n,j) for j in range(wins,n+1))/2**n
        boot=np.random.default_rng(14491+i).choice(x,(10000,30)).mean(1)
        ci=np.percentile(boot,[2.5,97.5]).tolist()
        assert abs(x.mean()-(means[h]-means[e]))<1e-12
        tests[str(stage)]=dict(gain=float(x.mean()),ci=ci,wins=wins,ties=30-n,p=p)
    prev=0
    for i,v in enumerate(sorted(tests.values(),key=lambda z:z['p'])):
        prev=min(1.,max(prev,(2-i)*v['p']))
        v['holm']=prev
        v['passed']=prev<=.05 and v['gain']>=.1 and v['ci'][0]>0
    return dict(means=means,tests=tests)

def record(path,obj):
    data=json.dumps(obj,indent=2,sort_keys=True)+'\n'
    if not path.exists():path.write_text(data)
    assert path.read_text()==data

if __name__=='__main__':
    if '--score' in sys.argv:record(root/'rows.json',{str(s):score(s) for s in seeds})
    result=analyze(json.loads((root/'rows.json').read_text()))
    record(root/'summary.json',result)
    print(result['tests'])
