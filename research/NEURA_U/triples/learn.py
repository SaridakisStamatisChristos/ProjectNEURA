from world3 import *
import sys
sys.path[:0]=['v4','series','.']
from run import train,Policy,trays
from policy import Agent

class Whole(Agent):
    def __init__(self,role,key):
        super().__init__(role,key)
        self.w={'image':self.w['image']}
        if role=='sender':self.w['out']=(self.rng.normal(size=(32,64))/np.sqrt(32)).astype('f')
        else:self.w['lookup']=(self.rng.normal(size=(64,32))/np.sqrt(32)).astype('f')
        self.m={k:np.zeros_like(v) for k,v in self.w.items()}
        self.v={k:np.zeros_like(v) for k,v in self.w.items()}
    def emit(self,x,sample=True):
        self.x=x
        self.h=np.tanh(x@self.w['image'])
        self.logits=self.h@self.w['out']
        y,self.d=self.choose(self.logits,sample)
        return (y[:,None]//[16,4,1]%4).astype('u1')
    def select(self,tray,m,sample=True):
        self.codes=m@[16,4,1]
        self.h=self.w['lookup'][self.codes]
        self.x=np.tanh(self.bank@self.w['image'])
        self.logits=np.take_along_axis(self.h@self.x.T,tray,axis=1)
        y,d=self.choose(self.logits,sample)
        self.d=np.zeros((len(m),64),'f')
        np.put_along_axis(self.d,tray,d,axis=1)
        return y
    def gradient(self,reward):
        d=self.d*((reward[:,None]-self.base)/len(reward))
        if self.role=='sender':
            return dict(out=self.h.T@d,image=self.x.T@((d@self.w['out'].T)*(1-self.h**2)))
        lookup=np.zeros_like(self.w['lookup'])
        np.add.at(lookup,self.codes,d@self.x)
        return dict(lookup=lookup,image=self.bank.T@((d.T@self.h)*(1-self.x**2)))

def worker(pipe,role,key,arm):
    model=Whole(role,key) if arm=='flat' else Policy(role,key,'3')
    if role=='receiver':model.bank=pipe.recv()
    while True:
        obs=pipe.recv()
        if obs is None:
            pipe.send(model.w)
            pipe.close()
            return
        pipe.send(model.emit(obs) if role=='sender' else model.select(*obs))
        model.learn(pipe.recv())

def stream(s,n):
    tr,_=split(s)
    t=np.random.default_rng([s,72]).choice(tr,n)
    a=np.random.default_rng([s,71]).permuted(np.tile(tr.astype('u1'),(n,1)),axis=1)
    return zip(t.reshape(-1,100),a.reshape(-1,100,32))

def fit(s,k,bank,n=50000):
    tr,test=split(s)
    visible=bank.copy()
    visible[test]=bank[tr[0]]
    assert len(np.unique(visible,axis=0))==32
    train.stream=stream
    train.worker=worker
    data=train.train(s,'flat' if k=='whole' else k,visible,n)
    p=root/f'{s}-{k}.npz'
    assert not p.exists()
    np.savez_compressed(p,**data)

if __name__=='__main__':
    bank=seal()
    for s in map(int,sys.argv[1:]):
        assert s in seeds
        for k in ('3','whole'):fit(s,k,bank)
