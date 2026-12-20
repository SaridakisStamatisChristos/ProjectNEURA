import json,sys,hashlib,gzip,math,statistics as st
from pathlib import Path
import numpy as np
from check import check

def delta(g,m):
    def avg(a,k):return st.mean(row[k] for row in m[a])
    if g==1:return avg('adaptive16_0','utility')-avg('random16_0','utility')
    if g==2:return m['adaptive8_4'][3]['first']-m['adaptive8_0'][3]['first']
    if g==3:return m[1]['structured']['held']-m[1]['holistic']['held']
    if g==4:return m['strict']['curve'][-1]-m['frozen']['curve'][-1]
    if g==5:return avg('adaptive8_0','accuracy')-avg('fixed4_0','accuracy')

def execute(out,read=False):
    if not __debug__:raise RuntimeError('Assertions required')
    if not read:
        import stream,pairs,visit
        out.mkdir(exist_ok=False)
    allrows={}
    rng=np.random.default_rng(8190)
    tests=[]
    streams={}
    for g in range(6):
        rows={}
        for phase,seeds in [('pilot',range(8101,8106)),('confirm',range(8111,8131))]:
            for seed in seeds:
                path=out/f'P{g}-{seed}.json.gz'
                if not read:
                    raw=pairs.execute(seed) if g==3 else visit.execute(seed) if g==4 else stream.execute(g,seed)
                    path.write_bytes(gzip.compress(json.dumps(raw,allow_nan=False).encode(),mtime=0))
                buf=gzip.decompress(path.read_bytes())
                raw=json.loads(buf)
                if g==0:streams[seed]=raw
                metrics=check(g,seed,raw,streams[seed])
                rows[seed]=dict(phase=phase,sha256=hashlib.sha256(buf).hexdigest(),
                                delta=delta(g,metrics),metrics=metrics)
            print('P',g,phase,'verified',len(seeds),flush=True)
        allrows[g]=rows
        if g:
            x=np.array([rows[i]['delta'] for i in range(8111,8131)])
            n,w=int(sum(x!=0)),int(sum(x>0))
            p=sum(math.comb(n,i) for i in range(w,n+1))/2**n
            ci=np.percentile(rng.choice(x,(10000,len(x))).mean(1),[2.5,97.5])
            tests.append(dict(gate=g,mean=float(x.mean()),ci=ci.tolist(),wins=w,n=n,p=p))
    adj=0
    for i,t in enumerate(sorted(tests,key=lambda a:a['p'])):
        adj=min(1.,max(adj,(5-i)*t['p']))
        t.update(holm=adj,supported=adj<=.05 and t['mean']>=.05 and t['ci'][0]>0)
    compact={g:{s:[r['sha256'],r['delta']] for s,r in rows.items()} for g,rows in allrows.items()}
    for name,data in [('scores',allrows),('lineage',compact),('tests',tests)]:
        path=out/(name+'.json')
        text=json.dumps(data,indent=None if name=='scores' else 2,allow_nan=False)+'\n'
        if read:assert path.read_text()==text
        else:path.write_text(text)
    print(tests)
if __name__=='__main__':execute(Path(sys.argv[1]),'--verify' in sys.argv)
