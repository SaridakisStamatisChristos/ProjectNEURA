import json,multiprocessing as mp,sys,math,hashlib,time,resource
from pathlib import Path
import numpy as np
from verify import check,symmetry
from game import run,isolated

def mean(a):
    return float(a[:5][~np.eye(5,dtype=bool)].mean())

def main(root,replay):
    if not __debug__:raise RuntimeError('Assertions required')
    start=time.monotonic()
    if not replay:root.mkdir()
    def save(name,obj):
        p=root/(name+'.json')
        text=json.dumps(obj,indent=2,allow_nan=False)+'\n'
        if replay:assert p.read_text()==text
        else:p.write_text(text)
    save('symmetry',symmetry())
    ctx=mp.get_context('spawn')
    c,b=ctx.Pipe()
    worker=ctx.Process(target=isolated,args=(b,))
    worker.start()
    b.close()
    lineages={}
    effects=[]
    try:
        for base in (11100,11200):
            rows=[]
            for n in [*range(1,6),*range(11,31)]:
                s=base+n
                path=root/f'{s}.npz'
                if replay:
                    with np.load(path,allow_pickle=False) as archive:d={k:archive[k] for k in archive.files}
                else:
                    d=run(s,c)
                    np.savez_compressed(path,**d)
                m=check(d,s)
                save(str(s),{k:v.tolist() for k,v in m.items()})
                h=hashlib.sha256()
                for k,v in sorted(d.items()):
                    if v.dtype.kind in 'iu':h.update(k.encode()+v.astype('<i4').tobytes())
                lineages[s]=h.hexdigest()
                if n>10:rows.append(m)
                if n in (5,30):print(s,'PASS',flush=True)
            matrices={k:np.mean([row[k] for row in rows],axis=0) for k in rows[0]}
            save('means'+str(base),{k:[round(mean(v),9),round(mean(v[5:]),9)] for k,v in matrices.items()})
            save('matrix'+str(base),{k:v.tolist() for k,v in matrices.items() if k in ['identity','A8','R64','unpaired','shared','oracle','mid_A8','hard_A8']})
            contrasts=[('identity',None),('A8','P8'),('A8','unpaired'),('mid_A8','mid_identity')] if base==11100 else [('A8','identity')]
            for x,y in contrasts:effects.append(np.array([mean(r[x])-(mean(r[y]) if y else .125) for r in rows]))
    finally:
        c.send_bytes(b'')
        c.close()
        worker.join(10)
        if worker.is_alive():worker.terminate()
        assert worker.exitcode==0
    rng=np.random.default_rng(11300)
    tests=[]
    for j,x in enumerate(effects,1):
        n,w=int(sum(x!=0)),int(sum(x>0))
        p=sum(math.comb(n,i) for i in range(w,n+1))/2**n
        ci=np.percentile(rng.choice(x,(10000,20)).mean(1),[2.5,97.5])
        tests.append(dict(gate=j,mean=float(x.mean()),ci=ci.tolist(),wins=w,n=n,p=p))
    adj=0
    for i,t in enumerate(sorted(tests,key=lambda a:a['p'])):
        adj=min(1.,max(adj,(5-i)*t['p']))
        t.update(holm=adj,supported=adj<=.05 and t['mean']>=.05 and t['ci'][0]>0)
    save('tests',tests)
    save('lineage',lineages)
    print(tests,time.monotonic()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':main(Path(sys.argv[1]),'--verify' in sys.argv)
