"""Fresh S1/S2 implementation. No campaign imports."""
import itertools, math, sys, json
from pathlib import Path
import numpy as np

def rng(*keys):
    return np.random.default_rng(keys)

def classify(seed,i,stream,x,y,test):
    w=rng(seed,stream,i).standard_normal((34,32))
    def basis(z):
        if i==0:return np.tanh(z@w[:3]+w[3])
        if i==1:
            h=np.zeros((len(z),32))
            for col in z.T:h=np.tanh(np.outer(col,w[0])+w[1]+h@(w[2:]/6))
            return h
        if i==2:
            a=np.array([np.tanh(np.outer(col,w[0])+w[j+1]) for j,col in enumerate(z.T)])
            p=np.exp((a@w[4])/6)
            return np.einsum('ij,ijk->jk',p,a)/p.sum(0)[:,None]
        if i==3:return np.eye(8)[np.packbits(z>=0,axis=1)[:,0]>>5]
        return np.column_stack([np.tanh(np.outer(col,w[0])+w[j+2]+(np.outer(z[:,j-1],w[1]) if j else 0)) for j,col in enumerate(z.T)])
    u,s,v=np.linalg.svd(basis(x),full_matrices=False)
    return (((basis(test)@v.T)*(s/(s*s+.01)))@u.T@np.eye(8)[y]).argmax(1)

def teach(pairs):
    counts=np.zeros((8,8),int)
    for symbol,target in pairs:counts[symbol,target]+=1
    return np.array([row.argmax() if row.sum() else k for k,row in enumerate(counts)])

def cohort(seed):
    words=np.array(list(itertools.product([-1,1],repeat=3)))
    gen=rng(seed,0)
    train,anchors,test=[np.tile(words,(k,1))+gen.uniform(-.1,.1,(8*k,3)) for k in (16,8,32)]
    targets=np.tile(np.arange(8),32)
    cells=[]
    for i in range(5):
        code=rng(seed,1,i).permutation(8)
        out=classify(seed,i,2,train,np.tile(code,16),np.vstack([anchors[:8],test]))
        for j in range(5):
            if i==j:continue
            local=rng(seed,4,j).permutation(8)
            inverse=classify(seed,j,5,words[local],np.arange(8),words)
            draws=rng(seed*1000+10*i+j).choice(8,8)
            # One complete active cycle. Order does not affect counts.
            maps=[np.arange(8),teach(zip(out[:8],local)),teach(zip(out[draws],local[draws]))]
            cells.append([int(sum(inverse[m[out[8:]]]==targets)) for m in maps])
    return cells

def evaluate(rows):
    a=np.mean(rows,axis=1)/256
    result=[]
    gen=rng(12300)
    for v in [a[:,0]-.125,a[:,1]-a[:,2]]:
        n=int(np.count_nonzero(v))
        wins=int(sum(v>0))
        p=sum(math.comb(n,k) for k in range(wins,n+1))/2**n
        ci=np.quantile(gen.choice(v,(10000,len(v))).mean(1),[.025,.975])
        result.append(dict(mean=float(v.mean()),ci=ci.tolist(),wins=wins,n=n,p=p))
    adj=0
    for i,t in enumerate(sorted(result,key=lambda d:d['p'])):
        adj=min(1,max(adj,(2-i)*t['p']))
        t.update(holm=adj,passed=bool(adj<=.05 and t['mean']>=.05 and t['ci'][0]>0))
    return dict(accuracy=a.mean(0).tolist(),tests=result)

if __name__=='__main__':
    phase=sys.argv[1]
    assert phase in ('pilot','confirm')
    seeds=range(12101,12106) if phase=='pilot' else range(12111,12131)
    cells={s:cohort(s) for s in seeds}
    assert all(np.shape(c)==(20,3) for c in cells.values())
    summary=evaluate(list(cells.values()))
    print(summary)
    data=json.dumps(dict(summary=summary,correct=cells))+'\n'
    path=Path(phase+'.json')
    if '--record' in sys.argv:path.write_text(data)
    else:assert path.read_text()==data
