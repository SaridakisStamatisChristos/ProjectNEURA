"""Descriptive capacity and a scalar audit of the edit search."""
from itertools import product, combinations
import numpy as np
from pathlib import Path
import sys,json

def refit(p,dev):
    def pairs(targets):
        for (x,y),a in p.items():
            for (u,v),b in targets.items():
                if x==u and y!=v:yield f'y{y}{v}',a,b
                if x!=u and y==v:yield f'x{x}{u}',a,b
    examples={}
    for k,a,b in pairs(p):examples.setdefault(k,[]).append((a,b))
    def edit(a,r):
        z=list(a)
        for i,v in r:z[i]=v
        return tuple(z)
    results=[]
    for n in range(1,4):
        options=[list(map(list,zip(idx,val))) for idx in combinations(range(3),n) for val in product(range(4),repeat=n)]
        table={}
        for k,group in examples.items():
            def loss(rule):
                return (sum(edit(a,rule)!=b for a,b in group),
                        sum(a[i]!=v for a,_ in group for i,v in rule))
            table[k]=min(options,key=loss)
        hits=sum(edit(a,table[k])==b for k,a,b in pairs(dev) if k in table)
        results.append(dict(size=n,hits=hits,table=table))
    return max(results,key=lambda r:r['hits'])

def run(root):
    from verify import send,check,parts
    bank=check()
    rows={}
    for s in range(14101,14131):
        tr,dev,test=parts(s)
        row=json.loads((root/f'{s}-row.json').read_text())
        rows[s]=row
        with np.load(root/f'{s}-3.npz') as w:
            def signals(ids):
                return {divmod(int(k),8):tuple(map(int,m)) for k,m in zip(ids,send(w,bank[ids],'3'))}
            assert refit(signals(tr),signals(dev))==json.loads((root/f'{s}-edit.json').read_text())
        with np.load(root/f'{s}-eval.npz') as a:
            for k in ('1','2','3','4','flat'):
                m=a['f_'+k+'msg']
                assert np.array_equal(m,np.tile(m[:40],(64,1)))
                counts=np.unique(m[:40],axis=0,return_counts=True)[1]
                row[k+'_unique']=len(counts)
                row[k+'_colliding_pairs']=int(sum(counts*(counts-1)//2))
                row[k+'_efficiency']=row['f_'+k]/min(1,4**m.shape[1]/40)
        if s==14101:
            params={}
            for arm in ('1','2','3','4','flat','silent'):
                with np.load(root/f'{s}-{arm}.npz') as ar:
                    params[arm]=sum(ar[k].size for k in ar.files if k!='log')
    print('parameter arrays including unused recurrent weights',params)
    for k in ('1','2','3','4','flat'):
        print(k,*[round(np.mean([r[k+'_'+x] for r in rows.values()]),6) for x in ('unique','colliding_pairs','efficiency')])
    print('single packet collapses',sum(r['occupied']==1 for r in rows.values()))
    print('4 better than 3',sum(r['f_4']>r['f_3'] for r in rows.values()))
    (root/'rows.json').write_text(json.dumps(rows,sort_keys=True,indent=1)+'\n')

if __name__=='__main__':run(Path(sys.argv[1]))
