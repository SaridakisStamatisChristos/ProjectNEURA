import gzip,hashlib,json,sys,math
from pathlib import Path
import numpy as np
import observer
from contextlib import nullcontext

def effect(g,scores):
    a,b,k=[None,('complete','ring','accuracy'),('mixed','strict','accuracy'),
           ('teach','frozen','across'),('common','skew','minority'),('change3','random','accuracy')][g]
    return scores[a]['stages'][-1][k]-scores[b]['stages'][-1][k]

def aggregate(items):
    x=items[0]
    if isinstance(x,dict):return {k:aggregate([v[k] for v in items]) for k in x if k not in ('matrix','initial_matrix','opportunities','agent')}
    if isinstance(x,list):return [aggregate([v[i] for v in items]) for i in range(len(x))]
    vals=[n for n in items if n is not None]
    return round(sum(vals)/len(vals),8) if vals else None

def main(root,verify):
    if not __debug__:raise RuntimeError('Assertions required')
    if not verify:
        import population as pop
        root.mkdir()
    tests,means,lineage=[],{},{}
    rng=np.random.default_rng(9190)
    for g in range(6):
        group=[]
        lineage[g]={}
        with (pop.Workers() if not verify and g==2 else nullcontext()) as pool:
            for phase,seeds in [('pilot',range(9101,9106)),('confirm',range(9111,9131))]:
                for s in seeds:
                    file=root/f'Q{g}-{s}.gz'
                    if not verify:
                        raw=pop.setup(s) if not g else {k:pop.run(g,s,k,v,pool) for k,v in pop.plans(g).items()}
                        file.write_bytes(gzip.compress(json.dumps(raw,separators=(',',':')).encode(),compresslevel=2,mtime=0))
                    buf=gzip.decompress(file.read_bytes())
                    raw=json.loads(buf)
                    if g:
                        observer.cross(g,raw)
                        scores={k:observer.assess(g,s,k,v) for k,v in raw.items()}
                    else:scores=observer.setup(raw)
                    digest=hashlib.sha256(buf).hexdigest()
                    lineage[g][s]=[digest,effect(g,scores) if g else None]
                    out=root/f'Q{g}-{s}.json'
                    text=json.dumps(scores,allow_nan=False)
                    if verify:assert out.read_text()==text
                    else:out.write_text(text)
                    if phase=='confirm':group.append(scores)
                print(g,phase,'PASS',flush=True)
        means[g]=aggregate(group)
        if g:
            x=np.array([lineage[g][s][1] for s in range(9111,9131)])
            n,w=int(sum(x!=0)),int(sum(x>0))
            p=sum(math.comb(n,i) for i in range(w,n+1))/2**n
            ci=np.percentile(rng.choice(x,(10000,20)).mean(1),[2.5,97.5])
            tests.append(dict(gate=g,mean=float(x.mean()),ci=ci.tolist(),wins=w,n=n,p=p))
    adj=0
    for i,t in enumerate(sorted(tests,key=lambda v:v['p'])):
        adj=min(1.,max(adj,(5-i)*t['p']))
        t.update(holm=adj,supported=adj<=.05 and t['mean']>=.05 and t['ci'][0]>0)
    for k,data in [('lineage',lineage),('means',means),('tests',tests)]:
        path=root/(k+'.json')
        text=json.dumps(data,indent=2,allow_nan=False)+'\n'
        if verify:assert text==path.read_text()
        else:path.write_text(text)
    print(tests)
if __name__=='__main__':main(Path(sys.argv[1]),'--verify' in sys.argv)
