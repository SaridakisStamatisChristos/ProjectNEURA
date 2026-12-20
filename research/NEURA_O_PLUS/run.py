import json,sys,math
from pathlib import Path
import numpy as np
from game import trial,bound
from replicate import replicate

def stats(rows,reps):
    def col(k):return np.array([r[k] for r in rows.values()])
    a = col('learned4')
    effects = [a-.25,a-col('learned2'),a-col('cyclic'),a-col('nuisance4'),
               col('learned4_hold_new')-.25,col('utility')-col('never'),np.array(list(reps.values()))-.25]
    rng = np.random.default_rng(991)
    tests = []
    for i,x in enumerate(effects,1):
        n = int(np.count_nonzero(x))
        wins = int(sum(x>0))
        p = sum(math.comb(n,j) for j in range(wins,n+1))/2**n
        ci = np.quantile(rng.choice(x,(10000,len(x))).mean(1),[.025,.975])
        tests.append(dict(gate='O+'+str(i),mean=float(x.mean()),ci=ci.tolist(),wins=wins,n=n,p=p))
    adj = 0.
    for j,t in enumerate(sorted(tests,key=lambda t:t['p'])):
        adj = min(1.,max(adj,(7-j)*t['p']))
        t.update(holm=adj,supported=t['mean']>=.05 and t['ci'][0]>0 and adj<=.05)
    return tests

if __name__=='__main__':
    root,out = map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    def save(name,data):
        (out/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    ceilings = {k:bound(k) for k in (1,2,4,8)}
    assert list(ceilings.values())==[.25,.5,1,1]
    save('bounds',ceilings)
    for name,seeds in [('pilot',range(7401,7406)),('confirm',range(7411,7431))]:
        rows = {s:trial(s,root,out) for s in seeds}
        save(name,rows)
        print(name,{k:float(np.mean([r[k] for r in rows.values()])) for k in rows[seeds[0]] if k!='confusion'},flush=True)
    reps = {s:replicate(s,out) for s in range(7511,7531)}
    save('replication',reps)
    save('tests',stats(rows,reps))
