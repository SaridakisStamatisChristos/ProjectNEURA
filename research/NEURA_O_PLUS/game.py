"""Model-assisted finite communication experiment."""
import itertools
from pathlib import Path
import numpy as np

H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]]) / 2
Q = np.arange(4)

def bound(k):
    # Optimal decoding for each mask maps each occupied token to one class.
    return max(len(set(m)) for m in itertools.product(range(k),repeat=4))/4

def world(seed, test):
    r = np.random.default_rng([seed,811,int(test)])
    y = np.repeat(Q, 128 if test else 64)
    sign = 2*((y[:,None] >> np.array([1,0])) & 1)-1
    c = sign*r.uniform(*((.7,.9) if test else (.2,.6)), sign.shape)
    m,n = r.uniform(1 if test else .45,1.35 if test else .8,(2,*sign.shape))
    x = np.stack([m,c,c,n],-1)@H + r.normal(0,.02,(*sign.shape,4))
    return np.concatenate([x,r.normal(size=(*sign.shape,2))],-1),y

def soft(x):
    p = np.exp(x-x.max(-1,keepdims=True))
    return p/p.sum(-1,keepdims=True)

def fit(seed,k,x,y):
    # D[m,q,a] predicts action a. L[m,c] averages losses over q for class c.
    w = np.random.default_rng([seed,1]).normal(0,.2,(3,k))
    d = np.random.default_rng([seed,2]).normal(0,.2,(k,4,4))
    truth = np.eye(4)[Q[:,None]^Q]
    a,b = [0.,0.],[0.,0.]
    for t in range(1,181):
        p,s = soft(x@w),soft(d)
        loss = -np.einsum('mqa,cqa->cm',np.log(s),truth)/4
        v = loss[y]
        dw = x.T@(p*(v-(p*v).sum(1,keepdims=True)))/len(x)
        target = (p.T@truth[y].reshape(len(y),16)).reshape(k,4,4)
        dd = (s*p.sum(0)[:,None,None]-target)/(4*len(y))
        for i,(par,g) in enumerate(((w,dw),(d,dd))):
            a[i] = .9*a[i]+.1*g
            b[i] = .999*b[i]+.001*g*g
            par -= .03*(a[i]/(1-.9**t))/(np.sqrt(b[i]/(1-.999**t))+1e-8)
    return w,d

def score(dec,tok,y):
    return float((dec[tok]==(y[:,None]^Q)).mean())

def repair(dec,token,y,policy=None):
    k = len(dec)
    clean = (dec[token]==(y[:,None]^Q)).mean(1)
    obs = np.stack([token,token,np.full_like(token,k),(token+1)%k])
    now = (np.vstack([dec,Q])[obs]==(y[:,None]^Q)).mean(2)
    gain = clean[None,:]-.15-now
    if policy is None:
        return np.array([gain[obs==i].sum()>0 for i in range(k+1)])
    ask = policy[obs]
    final = np.where(ask,clean,now)
    return dict(utility=float((final-.15*ask).mean()),never=float(now.mean()),
                always=float(clean.mean()-.15),request=float(ask.mean()),
                corrupt_error=float(1-final[-1].mean()))

def trial(seed,root,out):
    old = np.load(root/f'seed_{seed}.npz')
    xt,yt = world(seed,False)
    xe,ye = world(seed,True)
    state = dict(xt=xt,yt=yt,xe=xe,ye=ye)
    row = {}
    for arm in ('learned','nuisance'):
        v = old['dir_'+arm]
        state[arm] = v
        x = np.c_[xt@v,np.ones(len(yt))]
        z = np.c_[xe@v,np.ones(len(ye))]
        for k,hold in (itertools.product((1,2,4,8),(False,True)) if arm=='learned' else [(4,False)]):
            keep = yt!=3 if hold else yt>=0
            key = arm+str(k)+('_hold' if hold else '')
            w,d = fit(seed,k,x[keep],yt[keep])
            dec = d.argmax(-1)
            token = (z@w).argmax(1)
            state.update({key+'_w':w,key+'_d':d,key+'_token':token})
            if hold:
                for name,ids in [('seen',ye!=3),('new',ye==3)]:
                    row[key+'_'+name] = score(dec,token[ids],ye[ids])
            else:
                row[key] = score(dec,token,ye)
            if key=='learned4':
                perm = np.random.default_rng([seed,5]).permutation(len(ye))
                policy = repair(dec,(x@w).argmax(1),yt)
                state.update(perm=perm,policy=policy)
                row.update(repair(dec,token,ye,policy))
                row.update(cyclic=score(dec,(token+1)%4,ye),deleted=score(dec,token*0,ye),
                           shuffled=score(dec,token[perm],ye),
                           confusion=(np.eye(4,dtype=int)[ye].T@np.eye(4,dtype=int)[token]).tolist())
    np.savez_compressed(out/f'{seed}.npz',**state)
    return row
