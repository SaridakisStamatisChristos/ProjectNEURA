"""Offline verifier. No trainer imports. Run with assertions enabled."""
from pathlib import Path
import math,sys,json,itertools
import numpy as np

def verify(root,out):
    if not __debug__: raise RuntimeError('Assertions required')
    def read(name):return json.loads((out/(name+'.json')).read_text())
    def check(a,b):assert abs(a-b)<1e-12,(a,b)
    for k,b in read('bounds').items():
        # Count best attainable hits by summing occupied symbol counts.
        assert max(sum(i in c for i in range(int(k))) for c in itertools.product(range(int(k)),repeat=4))==4*b==min(4,int(k))
    assert set(read('bounds'))=={'1','2','4','8'}
    confirmed = []
    for phase,seeds in [('pilot',range(7401,7406)),('confirm',range(7411,7431))]:
        rows = read(phase)
        assert set(map(int,rows))==set(seeds)
        for seed in seeds:
            row = rows[str(seed)]
            src = np.load(root/f'seed_{seed}.npz')
            z = np.load(out/f'{seed}.npz')
            y = z['ye']
            assert np.array_equal(y,np.repeat(range(4),128))
            assert np.array_equal(z['yt'],np.repeat(range(4),64))
            assert not np.array_equal(z['xt'],z['xe'][:256])
            for arm in ['learned','nuisance']:
                v = z[arm]
                assert np.allclose(v,src['dir_'+arm],atol=1e-12,rtol=0)
                for k in ([1,2,4,8] if arm=='learned' else [4]):
                    for hold in ([False,True] if arm=='learned' else [False]):
                        key = arm+str(k)+('_hold' if hold else '')
                        w,d = z[key+'_w'],z[key+'_d']
                        assert w.shape==(3,k) and d.shape==(k,4,4)
                        assert np.isfinite(w).all() and np.isfinite(d).all()
                        def send(a):
                            return (np.einsum('ijk,k,jm->im',a,v,w[:2])+w[2]).argmax(1)
                        tokens = send(z['xe'])
                        assert np.array_equal(tokens,z[key+'_token'])
                        actions = d.argmax(2).tolist()
                        def hit(t,c):
                            return sum(actions[t][q]==(int(c)^q) for q in range(4))/4
                        def acc(ts,indices):
                            return sum(hit(ts[i],y[i]) for i in indices)/len(indices)
                        if hold:
                            check(row[key+'_seen'],acc(tokens,range(384)))
                            check(row[key+'_new'],acc(tokens,range(384,512)))
                        else:
                            check(row[key],acc(tokens,range(512)))
                            assert row[key]<=min(k/4,1)
                        if key!='learned4':continue
                        assert sorted(z['perm'])==list(range(512))
                        check(row['shuffled'],acc(tokens[z['perm']],range(512)))
                        check(row['cyclic'],acc((tokens+1)%4,range(512)))
                        check(row['deleted'],acc(tokens*0,range(512)))
                        counts = np.zeros((4,4),int)
                        for c,t in zip(y,tokens):counts[c,t]+=1
                        assert counts.tolist()==row['confusion']
                        actions.append(list(range(4)))
                        gain = np.zeros(5)
                        def events(t):return [t,t,4,(t+1)%4]
                        for t,c in zip(send(z['xt']),z['yt']):
                            for m in events(t):gain[m]+=hit(t,c)-.15-hit(m,c)
                        policy = gain>0
                        assert np.array_equal(policy,z['policy'])
                        asks = correct = initial = miss = 0
                        for t,c in zip(tokens,y):
                            for j,m in enumerate(events(t)):
                                asks+=int(policy[m])
                                initial+=hit(m,c)
                                final = hit(t if policy[m] else m,c)
                                correct+=final
                                if j==3:miss+=1-final
                        for name,value in dict(request=asks/2048,never=initial/2048,
                            always=row[key]-.15,utility=(correct-.15*asks)/2048,corrupt_error=miss/512).items():
                            check(row[name],value)
            if phase=='confirm':
                a = row['learned4']
                confirmed.append([a-.25,a-row['learned2'],a-row['cyclic'],a-row['nuisance4'],
                                  row['learned4_hold_new']-.25,row['utility']-row['never']])
    reps = read('replication')
    assert set(map(int,reps))==set(range(7511,7531))
    for i,seed in enumerate(range(7511,7531)):
        z = np.load(out/f'{seed}.npz')
        cells,labels = z['test'].T
        assert np.array_equal(labels,np.repeat(range(4),128))
        pred = z['decoder'][z['encoder'][cells]]
        value = float(np.mean(pred==(labels[:,None]^np.arange(4))))
        check(reps[str(seed)],value)
        confirmed[i].append(value-.25)
    rng = np.random.default_rng(991)
    tests = read('tests')
    assert len(tests)==7
    for i,(effects,t) in enumerate(zip(np.array(confirmed).T,tests),1):
        assert t['gate']==f'O+{i}'
        check(t['mean'],sum(effects)/20)
        ci = np.percentile(effects[rng.integers(20,size=(10000,20))].mean(1),[2.5,97.5])
        for a,b in zip(ci,t['ci']):check(a,b)
        n,wins = sum(effects!=0),sum(effects>0)
        assert (n,wins)==(t['n'],t['wins'])
        check(t['p'],sum(math.comb(n,j) for j in range(n-wins+1))/2**int(n))
    high = 0
    for j,t in enumerate(sorted(tests,key=lambda x:x['p'])):
        high = min(1,max(high,(7-j)*t['p']))
        check(high,t['holm'])
        assert t['supported']==(high<=.05 and t['mean']>=.05 and t['ci'][0]>0)
    print('PASS: 25 main seeds, 225 fits, 20 replications, all seven tests')

if __name__=='__main__':verify(*map(Path,sys.argv[1:]))
