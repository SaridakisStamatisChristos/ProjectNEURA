"""Independent feature replay, alternate adapter and statistics."""
from pathlib import Path
import numpy as np
import sys,json
from verify import check

def transform(x,i,w):
    if i==0:return np.tanh(x@w[:3]+w[3])
    if i==1:
        h=np.zeros((len(x),32))
        for j in range(3):h=np.tanh(np.outer(x[:,j],w[0])+w[1]+h@(w[2:]/6))
        return h
    if i==2:
        a=np.stack([np.tanh(np.outer(x[:,j],w[0])+w[j+1]) for j in range(3)],axis=1)
        p=np.exp(np.einsum('ijk,k->ij',a,w[4])/6)
        return (a*p[:,:,None]).sum(1)/p.sum(1)[:,None]
    if i==3:return np.eye(8)[sum((x[:,j]>=0)*2**(2-j) for j in range(3))]
    return np.hstack([np.tanh(np.outer(x[:,j],w[0])+w[j+2]+(np.outer(x[:,j-1],w[1]) if j else 0)) for j in range(3)])

def audit(root):
    if not __debug__:raise RuntimeError('Assertions required')
    words=np.array([[int(b)*2-1 for b in f'{i:03b}'] for i in range(8)])
    samples=[[] for _ in range(5)]
    for base in (11100,11200):
        for n in [*range(1,6),*range(11,31)]:
            seed=base+n
            with np.load(root/f'{seed}.npz') as ar:r={k:ar[k] for k in ar.files}
            scores=json.loads((root/f'{seed}.json').read_text())
            def hidden(i,x,stream):
                w=np.random.default_rng([seed,stream,i]).normal(size=(34,32))
                return transform(x,i%5,w)
            for i in range(10):
                H=hidden(i,r['train'],2)
                Y=np.eye(8)[np.tile(r[f'code{i}'],16)]
                coeff=np.linalg.lstsq(np.vstack([H,.1*np.eye(H.shape[1])]),np.vstack([Y,np.zeros((H.shape[1],8))]),rcond=None)[0]
                for split in ['anchor','test','mid','hard']:
                    assert np.array_equal((hidden(i,r[split],2)@coeff).argmax(1),r[split+str(i)])
                if i<5:
                    home=r['home'+str(i)]
                    z=hidden(i,words,5)
                    head=np.linalg.solve(z[home]@z[home].T+.01*np.eye(8),np.eye(8))
                    assert np.array_equal((z@z[home].T@head).argmax(1),r['dec'+str(i)])
            # Fresh implementation consumes a stream of paired symbols only.
            def build(public):
                state=list(range(8))
                for token in range(8):
                    labels=[y for x,y in public if x==token]
                    if labels:state[token]=min(labels,key=lambda y:(-labels.count(y),y))
                return state
            for i in range(10):
                for j in range(5):
                    key=f'{i}_{j}_'
                    pairs=list(zip(r[key+'Awire'][:8],r[key+'Alabel'][:8]))
                    adapter=build(pairs)
                    assert adapter==list(r[key+'A8'])
                    dec=r[f'dec{j}']
                    for mode,t in [('identity',range(8)),('A8',adapter)]:
                        hits=sum(dec[t[m]]==h%8 for h,m in enumerate(r[f'test{i}']))
                        assert hits/256==scores[mode][i][j]
            if n==1:
                from game import population
                import models
                original=models.predict
                # Poison every non-anchor evaluation prediction during feature generation.
                models.predict=lambda model,i,x:np.zeros(len(x),int) if len(x)==256 else original(model,i,x)
                try:poison=population(seed)
                finally:models.predict=original
                for i in range(10):
                    assert not poison[f"test{i}"].any()
                    assert np.array_equal(poison[f'anchor{i}'],r[f'anchor{i}'])
                from game import fit
                for i in range(10):
                    for j in range(5):
                        ids=r[f'{i}_{j}_A'][:8]
                        assert np.array_equal(fit(poison[f'anchor{i}'][ids],poison[f'home{j}'][ids]),r[f'{i}_{j}_A8'])
                for suffix in ('A8','log','unpaired'):
                    a=r['0_0_'+suffix]
                    saved=a.copy()
                    a.flat[0]=99
                    try:check(r,seed)
                    except (AssertionError,IndexError):pass
                    else:raise AssertionError('corruption accepted')
                    a[:]=saved
            if n<=5:continue
            def avg(key):return sum(scores[key][i][j] for i in range(5) for j in range(5) if i!=j)/20
            if base==11100:
                for k,v in enumerate([avg('identity')-.125,avg('A8')-avg('P8'),avg('A8')-avg('unpaired'),avg('mid_A8')-avg('mid_identity')]):samples[k].append(v)
            else:samples[4].append(avg('A8')-avg('identity'))
    rng=np.random.default_rng(11300)
    tests=json.loads((root/'tests.json').read_text())
    for x,t in zip(samples,tests,strict=True):
        poly=[1]
        for v in x:
            if v:poly=[a+b for a,b in zip([0]+poly,poly+[0])]
        assert t['p']==sum(poly[sum(v>0 for v in x):])/sum(poly)
        assert abs(sum(x)/20-t['mean'])<1e-12
        assert np.allclose(t['ci'],np.quantile(np.take(x,rng.integers(20,size=(10000,20))).mean(1),[.025,.975]))
    order=sorted(tests,key=lambda t:t['p'])
    for j,t in enumerate(order):
        h=min(1,max((5-i)*v['p'] for i,v in enumerate(order[:j+1])))
        assert h==t['holm'] and t['supported']==(h<=.05 and t['mean']>=.05 and t['ci'][0]>0)
    print('PASS: independent fits, adapter, replay, contamination and decisions')
if __name__=='__main__':audit(Path(sys.argv[1]))
