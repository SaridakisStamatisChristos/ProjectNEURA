"""Private batch policies. Receiver deduplicates identical image rows before projection."""
import numpy as np
from policy import Agent

class Policy(Agent):
    def __init__(self,role,key,arm):
        super().__init__(role,key)
        self.width=1 if arm=='flat' else (3 if arm=='silent' else int(arm))
        if arm=='flat' and role=='sender':
            self.w['out']=(self.rng.normal(size=(32,64))/np.sqrt(32)).astype('f')
            self.m['out']=np.zeros_like(self.w['out'])
            self.v['out']=np.zeros_like(self.w['out'])

    def emit(self,x,sample=True):
        self.x=x
        w=self.w
        h=np.tanh(x@w['image'])
        self.states=[h]
        self.d=[]
        tokens=[]
        for j in range(self.width):
            t,d=self.choose(h@w['out'],sample)
            tokens.append(t)
            self.d.append(d)
            if j+1<self.width:
                h=np.tanh(h@w['rec']+w['token'][t])
                self.states.append(h)
        self.wire=np.column_stack(tokens).astype('u1')
        if w['out'].shape[1]==64:
            return ((self.wire//np.array([16,4,1]))%4).astype('u1')
        return self.wire

    def select(self,tray,m,sample=True):
        w=self.w
        self.wire=m
        h=np.zeros((len(m),32),'f')
        self.states=[h]
        for t in m.T:
            h=np.tanh(h@w['rec']+w['token'][t])
            self.states.append(h)
        self.images=np.tanh(self.bank@w['image'])
        self.order=tray
        y,d=self.choose(np.take_along_axis(h@self.images.T,tray,axis=1),sample)
        self.d=np.zeros((len(d),len(self.bank)),dtype=d.dtype)
        np.put_along_axis(self.d,tray,d,axis=1)
        return y

    def gradient(self,reward):
        if self.role=='sender':return super().gradient(reward)
        delta=self.d*((reward[:,None]-self.base)/len(reward))
        grad={'image':self.bank.T@((delta.T@self.states[-1])*(1-self.images**2)),
              'rec':np.zeros_like(self.w['rec']),'token':np.zeros_like(self.w['token'])}
        dh=delta@self.images
        for j in range(len(self.states)-1,0,-1):
            da=dh*(1-self.states[j]**2)
            grad['rec']+=self.states[j-1].T@da
            np.add.at(grad['token'],self.wire[:,j-1],da)
            dh=da@self.w['rec'].T
        return grad

def worker(pipe,role,key,arm):
    model=Policy(role,key,arm)
    if role=='receiver':model.bank=pipe.recv()
    while True:
        obs=pipe.recv()
        if obs is None:
            pipe.send(model.w)
            pipe.close()
            return
        action=model.emit(obs) if role=='sender' else model.select(*obs)
        pipe.send(action)
        model.learn(pipe.recv())
