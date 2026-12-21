"""Reconstruct scores from saved events without the primary evaluation helpers."""
import numpy as np
from pathlib import Path
import json,itertools

def read(name):return json.loads(Path(name+'.json').read_text())
def data(s,name):
    with np.load(f'data/{s}-{name}.npz') as f:return dict(f)
def same(a,b):assert abs(a-b)<1e-12,(a,b)

def dialogue(row):
    s=row['seed']
    tape=data(s,'eval')
    dots=np.array(list(itertools.product(range(4),repeat=4))).repeat(4,0)
    rows=np.arange(1024)%4
    idx=np.arange(1024)
    goal=dots[idx,rows]
    delta=[]
    for arm in ['talk','one','dummy','replay']:
        m=data(s,arm)
        rng=np.random.default_rng([s,11])
        n=len(m['log'])
        grid=rng.integers(4,size=(n,4),dtype='u1')
        clue=rng.integers(4,size=n,dtype='u1')
        assert np.array_equal(grid[np.arange(n),clue]==m['log'][:,3],m['log'][:,4])
        def send(key):return m['A'+key][dots+[0,4,8,12]].sum(1)
        first=send('a').argmax(1)
        head=send('b')
        for mode in ('hidden','clear'):
            k=arm+'_'+mode
            a,b,c,y=tape[k].T
            assert np.array_equal(a,first)
            def listener(key):
                z=m['B'+key][rows]
                if mode=='clear':z+=m['B'+key][4+goal]
                return z
            if arm=='one':
                mid=head.argmax(1)
                end=send('c').argmax(1)
            else:
                mid=(listener('q')+m['Bfirst'][first]).argmax(1)
                if arm=='dummy':mid[:]=0
                if arm=='replay':
                    p=np.random.default_rng([s,31]).permutation(1024)
                    mid=np.roll(mid[p],1)[np.argsort(p)]
                def respond(reply):
                    return head[idx[:,None],reply[:,None]*4+np.arange(4)].argmax(1)
                end=respond(mid)
            assert np.array_equal(mid,b) and np.array_equal(end,c)
            z=listener('answer').reshape(1024,3,4,4)
            def act(last):
                return (z[idx,0,a]+z[idx,1,b]+z[idx,2,last]+listener('bias')).argmax(1)
            assert np.array_equal(y,act(c))
            score=np.count_nonzero(goal==y)
            same(row[k],score/1024)
            if arm!='talk':continue
            errors=0
            for j in (1,2,3):
                other=mid[4*(idx//4)+(rows-j)%4]
                change=respond(other)
                guess=act(change)
                assert np.array_equal(tape[k+str(j)],np.stack([other,change,guess],1))
                errors+=score-np.count_nonzero(guess==goal)
            assert row[mode+'_loss_count']==errors
            delta.append(errors)
    same((delta[0]-delta[1])/3072,row['Y3'])

def population(row):
    s=row['seed']
    for arm in ('stable','reset','shuffle','grow'):
        f=data(s,arm)
        l=f['log']
        n=len(l)
        assert np.array_equal(l[:,3]==l[:,7],l[:,8])
        if arm!='grow':
            rates=[]
            for j in range(4):
                left=n*(40+15*j)//100
                sample=l[left:left+n//20]
                assert np.all(sample[:,0]==j+1)
                rates.append(np.count_nonzero(sample[:,3]==sample[:,7])/(n//20))
            same(sum(rates)/4,row[arm])
            continue
        def outcomes(A,B,w):
            packets=[];ok=[]
            for p in range(w):
                u,v,t=[int(a.argmax()) for a in np.split(A[p],3)]
                packets.append(16*u+4*v+t)
                ok.append(int((B[u]+B[4+v]+B[8+t]).argmax())==p)
            return packets,ok
        for j,r in enumerate(row['growth']['stages']):
            A=f['postA'][j,0]
            B=f['postB'][j,0]
            code,ok=outcomes(A,B,2+j)
            assert code==r['code'] and sum(ok)==r['correct']
            g=data(s,'adapt'+str(j))
            for phase,k in [('pre','before'),('post','after')]:
                _,flags=outcomes(g[phase+'A'][0,0],g[phase+'B'][0,0],2+j)
                same(sum(flags)/(j+2),r[k])
            stage=l[l[:,0]==j]
            acquired=None
            for stop in range(500,len(stage)+1,500):
                batch=stage[stop-500:stop]
                if j:batch=batch[batch[:,3]==j+1]
                if len(batch) and 4*batch[:,8].sum()>=3*len(batch):
                    acquired=stop
                    break
            assert r['acquired']==acquired

if __name__=='__main__':
    for name in ['pilot','dialogue']:
        for row in read(name):dialogue(row)
        print(name,'independent packet replay passed',flush=True)
    for name in ['culture_pilot','culture']:
        for row in read(name):population(row)
        print(name,'independent turnover and growth checks passed')
