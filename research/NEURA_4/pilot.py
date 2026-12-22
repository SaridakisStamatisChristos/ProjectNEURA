"""Four eight-way sensor banks and four eight-way motor outputs."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'NEURA_Y'))
from roles import Policy

SEEDS=range(40101,40106)
ALL=np.indices((8,)*4,dtype='u1').reshape(4,-1).T
DATA=Path('data')
def rng(s,k):return np.random.default_rng([s,k])

def split(s):
    r=rng(s,1)
    key=sum(r.permutation(8)[x] for x in ALL.T)%8
    groups=[ALL[key>=2],ALL[key<2]]
    for x,n in zip(groups,[6,2]):
        for j in range(4):
            assert (np.unique(np.delete(x,j,axis=1),axis=0,return_counts=True)[1]==n).all()
    return groups

def features(x):return np.eye(8,dtype='f')[x].reshape(-1,32)
def logits(x,w):return (features(x)@w).reshape(-1,4,8)
def greedy(x,w):return logits(x,w).argmax(2).astype('u1')

class Agent(Policy):
    def __init__(self,s,k):
        super().__init__([s,k],{'W':(32,32)})
        self.base=.125
    def act(self,x):
        self.x=features(x)
        p=(self.x@self.w['W']).reshape(-1,8)
        p=np.exp(p-p.max(1,keepdims=True))
        p/=p.sum(1,keepdims=True)
        a=(p.astype(float).cumsum(1)<self.r.random((len(p),1))).sum(1).clip(max=7)
        p[np.arange(len(p)),a]-=1
        self.d=-p.reshape(-1,32)
        return a.reshape(-1,4).astype('u1')
    def learn(self,r):
        g=self.x.T@(self.d*((r[:,None]-self.base)/len(r)))
        self.update({'W':g},r,.04)

def play(x,A,B,book=None,exact=False):
    records=[]
    for i in range(0,len(x),32):
        t=x[i:i+32]
        m=A.act(t) if book is None else book[i:i+32]
        y=B.act(m)
        hits=(t==y).sum(1)
        reward=(hits==4).astype("f") if exact else hits.astype('f')/4
        if book is None:A.learn(reward)
        B.learn(reward)
        records.append(np.column_stack((t,m,y,hits)).astype('u1'))
    return np.vstack(records)

def train(s,exact=False):
    familiar,_=split(s)
    A,B=Agent(s,2),Agent(s,3)
    x=familiar[rng(s,4).integers(len(familiar),size=100000)]
    log=play(x,A,B,exact=exact)
    return dict(log=log,A=A.w['W'],B=B.w['W'])

def save(path,d):
    if path.exists():
        with np.load(path) as old:
            assert set(old)==set(d)
            for k,v in d.items():assert np.array_equal(old[k],v)
    else:np.savez_compressed(path,**d)

if __name__=='__main__':
    DATA.mkdir(exist_ok=True)
    for s in SEEDS:
        d=train(s)
        save(DATA/f'{s}.npz',d)
        print(s,d['log'][-10000:,-1].mean()/4,flush=True)
