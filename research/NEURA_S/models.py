"""Private random-feature learners with independent supervised readouts."""
import numpy as np
NAMES=['MLP','recurrent','attention','table','graph']
X=2*((np.arange(8)[:,None]>>np.array([2,1,0]))&1)-1
def features(x,i,w):
    if i==0:return np.tanh(np.c_[x,np.ones(len(x))]@w[:4])
    if i==1:
        h=np.zeros((len(x),32))
        for t in x.T:h=np.tanh(t[:,None]*w[0]+w[1]+h@w[2:]/6)
        return h
    if i==2:
        h=np.tanh(x[:,:,None]*w[0]+w[1:4])
        scores=h@w[4]/6
        weights=np.exp(scores-scores.max(1,keepdims=True))
        return (weights[:,None]@h)[:,0]/weights.sum(1,keepdims=True)
    if i==3:return np.eye(8)[(x>=0)@np.array([4,2,1])]
    # Directed path with self features and predecessor messages.
    prev=np.c_[np.zeros(len(x)),x[:,:2]]
    return np.tanh(x[:,:,None]*w[0]+prev[:,:,None]*w[1]+w[2:5]).reshape(len(x),-1)
def train(seed,i,x,y):
    w=np.random.default_rng(seed).normal(size=(34,32))
    h=features(x,i,w)
    head=np.linalg.solve(h.T@h+.01*np.eye(h.shape[1]),h.T@np.eye(8)[y])
    return w,head
def predict(model,i,x):
    return (features(x,i,model[0])@model[1]).argmax(1)

def population(s):
    r=np.random.default_rng([s,0])
    data={}
    for name,n,eps in [('train',16,.1),('anchor',8,.1),('test',32,.1),('mid',32,.65),('hard',32,1.4)]:
        data[name]=np.tile(X,(n,1))+r.uniform(-eps,eps,(8*n,3))
    for k,eps in [('mid',.65),('hard',1.4)]:
        u=np.tile(X,(32,1))+r.uniform(-eps,eps,(256,3))
        u[:128,0]=3
        data[k+'unknown']=u
    assert len(np.unique(np.vstack(list(data.values())),axis=0))==sum(map(len,data.values()))
    models=[]
    for j in range(10):
        i=j%5
        perm=np.random.default_rng([s,1,j]).permutation(8)
        code=perm[np.arange(8)//2] if j>=5 else perm
        model=train([s,2,j],i,data['train'],np.tile(code,16))
        models.append(model)
        data[f'code{j}']=code
        data[f'head{j}']=model[1]
        for name in ('test','anchor','mid','hard','midunknown','hardunknown'):
            data[f'{name}{j}']=predict(model,i,data[name])
        data[f'clean{j}']=predict(model,i,X)
        ctrl=train([s,3,j],i,X[code],np.arange(8))
        data[f'ctrl{j}']=predict(ctrl,i,X)
        data[f'ctrlhead{j}']=ctrl[1]
        models.append(ctrl)
        if j<5:
            home=np.random.default_rng([s,4,j]).permutation(8)
            receiver=train([s,5,j],i,X[home],np.arange(8))
            data[f'home{j}']=home
            data[f'dec{j}']=predict(receiver,i,X)
            data[f'dechead{j}']=receiver[1]
            models.append(receiver)
    assert len({id(m[1]) for m in models})==25
    assert all(v.min()>=0 and v.max()<8 for k,v in data.items() if v.ndim==1)
    return data
