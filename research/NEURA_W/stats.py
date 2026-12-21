from events import *
import math,sys

def score(s):
    rule=json.loads(Path('locks.json').read_text())[str(s)]['rule']
    with np.load(f'data/{s}-eval.npz') as ar:d=dict(ar)
    row={}
    t,a,m=d['t'],d['a'],d['m']
    ids=split(s)[1]
    assert np.array_equal(t,np.tile(ids,64))
    assert np.array_equal(np.sort(a,axis=1),np.sort(table(ids)[t,:4],axis=1))
    u=d['u']
    assert np.array_equal(np.sort(d['a2'],axis=1),np.sort(np.column_stack([u,REV[u]]),axis=1))
    for j in ids:assert np.sum((u==j)&(d['a2'][:,0]==j))==np.sum((u==j)&(d['a2'][:,1]==j))==32
    assert np.array_equal(np.sort(d['shufflem']@[16,4,1]),np.sort(m@[16,4,1]))
    def hit(key,tray,goal):
        act=d[key]
        ok=tray[np.arange(len(goal)),act]==goal
        assert np.array_equal(ok,(tray==goal[:,None]).argmax(1)==act)
        return ok
    for k,name in [('fp','familiar'),('fs','familiar_shuffle')]:
        row[name]=float(hit(k,d['fa'],d['ft']).mean())
    for k,name in [('p2','pair'),('sh2','pair_shuffle')]:
        row[name]=float(hit(k,d['a2'],u).mean())
    original=hit('p',a,t)
    row['accuracy']=float(original.mean())
    row['bag']=float(hit('bp',a,t).mean())
    row['shuffle']=float(hit('shufflep',a,t).mean())
    row['role_error']=float(hit('p',a,REV[t]).mean())
    row['W2']=row['accuracy']-max(.5,row['bag'])
    perms=list(permutations(range(4)))
    manual=np.array([[perms[v][z[j]] for j,v in zip(*rule)] for z in m])
    assert np.array_equal(manual,d['editm']) and np.array_equal(m[:,::-1],d['backm'])
    assert np.array_equal((manual!=m).sum(1),(d['randomm']!=m).sum(1))
    row['coverage']=float((manual!=m).any(1).mean())
    for name in ['edit','random','back','video']:
        ok=original&hit(name+'p',a,REV[t])&(d[name+'m']!=m).any(1)
        row[name]=float(ok.mean())
    row['W3']=row['edit']-max(row['random'],row['back'])
    return row

def summarize(rows):
    assert set(rows)==set(map(str,CONFIRM))
    means={k:math.fsum(r[k] for r in rows.values())/30 for k in rows['15101']}
    old=json.loads(Path('../NEURA_U/series/data/summary.json').read_text())['tests']
    tests={k:dict(p=v['p']) for k,v in old.items()}
    for i,k in enumerate(['W2','W3']):
        x=np.array([rows[str(s)][k] for s in CONFIRM])
        n=int(np.count_nonzero(x))
        wins=int(sum(x>0))
        p=sum(math.comb(n,j) for j in range(wins,n+1))/2**n
        boot=np.random.default_rng(15902+i).choice(x,(10000,30)).mean(1)
        ci=np.percentile(boot,[2.5,97.5]).tolist()
        tests[k]=dict(p=p,wins=wins,ties=30-n,ci=ci,gain=means[k])
    prev=0
    for i,k in enumerate(sorted(tests,key=lambda k:tests[k]['p'])):
        v=tests[k]
        prev=min(1.,max(prev,(11-i)*v['p']))
        v['holm']=prev
        if k.startswith('W'):
            v['passed']=prev<=.05 and v['gain']>=.1 and v['ci'][0]>0 and (k!='W3' or means['edit']>=.5)
    return dict(means=means,tests=tests)

def record(p,d):
    p=Path(p)
    if not p.exists():p.write_text(json.dumps(d,sort_keys=True,indent=2)+'\n')
    assert json.loads(p.read_text())==d

if __name__=='__main__':
    if '--score' in sys.argv:record('rows.json',{str(s):score(s) for s in CONFIRM})
    result=summarize(json.loads(Path('rows.json').read_text()))
    print(result)
    record('summary.json',result)
