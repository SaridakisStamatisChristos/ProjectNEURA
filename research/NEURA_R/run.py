import sys,json,time,resource,math,hashlib
from pathlib import Path
import numpy as np
import verify as v

seeds=[*range(10101,10106),*range(10111,10131)]
def gains(row):
    a,b,c,d=row
    base=min(a['b4_'+k]['mse'] for k in ('cat','latent'))
    return [1-a['b4_hybrid']['mse']/base,1-b['joint']/a['b4_hybrid']['mse'],
            1-c['learned']['p12']/c['hamming']['p12'],
            d['Nhybrid_0_380_0']['shape']-max(d['N'+k+'_0_380_0']['shape'] for k in ('cat','latent'))]

def test(rows):
    rng=np.random.default_rng(10190)
    effects=np.array([gains(rows[i]) for i in seeds[5:]])
    tests=[]
    for j,x in enumerate(effects.T,1):
        n,w=int(sum(x!=0)),int(sum(x>0))
        p=sum(math.comb(n,i) for i in range(w,n+1))/2**n
        ci=np.percentile(rng.choice(x,(10000,len(x))).mean(1),[2.5,97.5])
        tests.append(dict(gate=j,mean=float(x.mean()),ci=ci.tolist(),wins=w,n=n,p=p))
    adj=0
    for i,t in enumerate(sorted(tests,key=lambda a:a['p'])):
        adj=min(1.,max(adj,(4-i)*t['p']))
        t.update(holm=adj,supported=adj<=.05 and t['mean']>=.05 and t['ci'][0]>0)
    return tests

def aggregate(rows):
    x=rows[0]
    if isinstance(x,dict):return {k:aggregate([r[k] for r in rows]) for k in x}
    if isinstance(x,list):return [aggregate([r[i] for r in rows]) for i in range(len(x))]
    return round(float(np.mean(rows)),9)

def main(out,dataset,replay=False):
    if not __debug__:raise RuntimeError('Assertions required')
    start=time.process_time()
    if not replay:
        import experiment as e
        out.mkdir()
        print('R0',e.contract(),flush=True)
        nset=e.language(dataset)
    rows={s:[] for s in seeds}
    lineage={}
    raw={}
    profile={}
    for g,fn in enumerate((v.check1,v.check2,v.check3,v.check4),1):
        clock=time.process_time()
        for s in seeds:
            file=out/f'{s}.npz'
            if replay:
                if g==1:
                    with np.load(file,allow_pickle=False) as z:raw[s]={k:z[k] for k in z.files}
            else:
                if g==1:raw[s]={}
                r=raw[s]
                a=e.physical(s)
                if g==1:e.base(s,a,r)
                b={k[2:]:val for k,val in r.items() if k.startswith('O_')}
                if g==2:e.specialize(b,r)
                if g==3:
                    e.robust(s,r)
                    e.receive(r)
                if g==4:
                    e.transfer(s,a,b,nset,r)
                    np.savez_compressed(file,**r)
            rows[s].append(fn(raw[s]))
            if s in (10105,10130):print(g,s,'passed',flush=True)
        profile[g]=time.process_time()-clock
    for s,r in raw.items():
        digest=hashlib.sha256()
        for k in sorted(r):
            if k.endswith(('_wire','_noisy')) or k.startswith(('sent_','recv_','noise_')):
                digest.update(k.encode()+r[k].tobytes())
        lineage[s]=dict(wire=digest.hexdigest(),mask=int(r['chosen']),effects=np.round(gains(rows[s]),9).tolist())
    tests=test(rows)
    means=aggregate([rows[i] for i in seeds[5:]])
    for k,data in [('scores',rows),('lineage',lineage),('means',means),('tests',tests)]:
        path=out/(k+'.json')
        text=json.dumps(data,indent=None if k=='scores' else 2,allow_nan=False)+'\n'
        if replay:assert text==path.read_text()
        else:path.write_text(text)
    profile.update(cpu=time.process_time()-start,maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(tests,profile)
    if not replay:(out/'profile.json').write_text(json.dumps(profile,indent=2)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],'--verify' in sys.argv)
