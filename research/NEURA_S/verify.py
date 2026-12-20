from collections import Counter
import itertools
import numpy as np

def symmetry():
    hits=Counter(sum(i==v for i,v in enumerate(p)) for p in itertools.permutations(range(8)))
    assert sum(hits.values())==40320 and sum(n*k for k,n in hits.items())==40320
    return hits

def scalar(a,b):
    out=[]
    for m in range(8):
        choices=[int(y) for x,y in zip(a,b) if x==m]
        out.append(max(range(8),key=choices.count) if choices else m)
    return np.array(out)

def check(d,s):
    metrics={}
    def add(k,i,j,v):
        metrics.setdefault(k,np.zeros((10,5)))[i,j]=v
    truth=np.arange(256)%8
    for i in range(10):
        wire=d['test'+str(i)]
        assert wire.shape==(256,) and np.all((wire>=0)&(wire<8))
        oracle=sum(max(Counter(truth[wire==m]).values(),default=0) for m in range(8))/256
        for j in range(5):
            get=lambda k:d[f'{i}_{j}_{k}']
            home,dec=d[f'home{j}'],d[f'dec{j}']
            assert sorted(home)==list(range(8))
            add('oracle',i,j,oracle)
            add('shared',i,j,np.mean(d[f'ctrl{i}'][wire]==truth))
            seed=s*1000+10*i+j
            rng=np.random.default_rng(seed)
            assert np.array_equal(get('P'),rng.integers(8,size=64))
            assert np.array_equal(get('A'),np.tile(rng.permutation(8),8))
            for k in ('A','P'):
                ids=get(k)
                assert np.array_equal(get(k+'wire'),d[f'anchor{i}'][np.arange(64)//8*8+ids])
                assert np.array_equal(get(k+'label'),home[ids])
            r=np.random.default_rng(seed+1)
            seq=[list(r.permutation(8)) for _ in range(8)]
            locked=set()
            for h,(m,y,ok) in enumerate(get('log'),1):
                assert m==get('Pwire')[h-1] and y==seq[m][0] and ok==(dec[y]==get('P')[h-1])
                if ok:locked.add(m)
                elif m not in locked:
                    seq[m]=seq[m][1:] or list(r.permutation(8))
                if h in (1,4,8,16,32,64):
                    assert list(get('R'+str(h)))==[a[0] for a in seq]
            for k in ['identity','unpaired','random']+[m+str(n) for m in 'APR' for n in (1,4,8,16,32,64)]:
                table=get(k)
                if k[0] in 'AP':
                    n=int(k[1:])
                    ref=scalar(get(k[0]+'wire')[:n],get(k[0]+'label')[:n])
                    assert np.array_equal(ref,table)
                    if k=='A8' and s>=11200:table=ref
                if k=='unpaired':
                    a,b=get('src'),get('tgt')
                    assert sorted(a)==sorted(d[f'clean{i}']) and sorted(b)==sorted(home)
                    order=lambda v:sorted(range(8),key=lambda x:-list(v).count(x))
                    assert all(table[x]==y for x,y in zip(order(a),order(b)))
                assert table.shape==(8,) and min(table)>=0 and max(table)<8
                msg=table[wire]
                pred=dec[msg]
                add(k,i,j,np.mean(pred==truth))
                add(k+'_equal',i,j,np.mean(msg==home[truth]))
            for split in ('mid','hard'):
                reject=lambda v:(np.abs(np.abs(v)-1).max(1)>.75)
                drop=reject(d[split])
                unknown=reject(d[split+'unknown'])
                add(split+'_far',i,j,unknown[:128].mean())
                add(split+'_overlap',i,j,unknown[128:].mean())
                add(split+'_coverage',i,j,1-drop.mean())
                add(split+'_brier',i,j,(drop.mean()+1-unknown.mean())/2)
                for k in ('identity','A8'):
                    y=dec[get(k)[d[split+str(i)]]]
                    name=split+'_'+k
                    add(name,i,j,((y==truth)&~drop).mean())
                    add(name+'_accepted',i,j,(y[~drop]==truth[~drop]).mean() if (~drop).any() else 0)
                    add(name+'_raw',i,j,(y==truth).mean())
                    for op,fn in [('less',lambda v:v[:,None]<np.arange(8)),('parity',lambda v:v[:,None]%2==np.arange(8)%2)]:
                        add(name+'_'+op,i,j,((fn(y)==fn(truth))&~drop[:,None]).mean())
    return metrics
