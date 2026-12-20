"""Aligned channels are imposed. Symbol meanings are learned."""
import numpy as np

def soft(x):
    p=np.exp(x-x.max(axis=1,keepdims=True))
    return p/p.sum(axis=1,keepdims=True)

def execute(seed):
    rng=np.random.default_rng(seed)
    diagonal=rng.permutation(4)
    y=np.array(list(np.ndindex(4,4)))
    x=np.eye(4)[y].reshape(16,8)
    hold=diagonal[y[:,0]]==y[:,1]
    result=[]
    heads=[(np.random.default_rng([seed,j,1]).normal(0,.2,(8,4)),
            np.random.default_rng([seed,j,2]).normal(0,.2,(4,4))) for j in range(2)]
    inventory=rng.permutation(16)
    shuffle=rng.permutation(16)
    for size in (3,4):
        train=(y.max(1)<size)&~hold
        tokens=[]
        for j,(w,d) in enumerate(heads):
            a,b=[0.,0.],[0.,0.]
            X=x[train]
            labels=np.eye(4)[y[train,j]]
            for t in range(1,181):
                p,s=soft(X@w),soft(d)
                loss=-labels@np.log(s).T
                dw=X.T@(p*(loss-(p*loss).sum(1,keepdims=True)))/len(X)
                dd=(s*p.sum(0)[:,None]-p.T@labels)/len(X)
                for i,(par,g) in enumerate(((w,dw),(d,dd))):
                    a[i]=.9*a[i]+.1*g
                    b[i]=.999*b[i]+.001*g*g
                    par-=.03*(a[i]/(1-.9**t))/(np.sqrt(b[i]/(1-.999**t))+1e-8)
            tokens.append((x@w).argmax(1))
        m=4*tokens[0]+tokens[1]
        decoder=np.array([4*heads[0][1][i//4].argmax()+heads[1][1][i%4].argmax() for i in range(16)])
        holistic=np.where(train,inventory,inventory[np.flatnonzero(train)[0]])
        trials={}
        for arm,wire,out in [('structured',m,decoder[m]),('oracle',np.arange(16),np.arange(16)),
                             ('holistic',holistic,np.argsort(inventory)[holistic]),
                             ('shuffled',shuffle[m],decoder[shuffle[m]]),
                             ('substitute',(m+4)%16,decoder[(m+4)%16])]:
            trials[arm]=[wire.tolist(),out.tolist()]
        result.append(dict(train=np.flatnonzero(train).tolist(),hold=np.flatnonzero(hold).tolist(),
                           heads=[[w.tolist(),d.tolist()] for w,d in heads],trials=trials,
                           inventory=inventory.tolist(),shuffle=shuffle.tolist()))
    return result
