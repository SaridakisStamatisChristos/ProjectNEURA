"""Independent sampled softmax policies. No evaluator or partner weights."""
import numpy as np

class Policy:
    def __init__(self,key,dims):
        self.r=np.random.default_rng(key)
        self.w={k:self.r.normal(0,.1,shape).astype('f') for k,shape in dims.items()}
        self.m={k:np.zeros_like(v) for k,v in self.w.items()}
        self.v={k:np.zeros_like(v) for k,v in self.w.items()}
        self.step=0
        self.base=.25
    def draw(self,z):
        p=np.exp(z-z.max(1,keepdims=True))
        p/=p.sum(1,keepdims=True)
        a=(p.astype(float).cumsum(1)<self.r.random((len(z),1))).sum(1).clip(max=3).astype('u1')
        p[np.arange(len(z)),a]-=1
        return a,-p
    def update(self,g,reward,rate=.03):
        self.step+=1
        self.base=.95*self.base+.05*float(reward.mean())
        for k,d in g.items():
            self.m[k]=.9*self.m[k]+.1*d
            self.v[k]=.999*self.v[k]+.001*d*d
            self.w[k]+=rate*(self.m[k]/(1-.9**self.step))/(np.sqrt(self.v[k]/(1-.999**self.step))+1e-8)

def sender(pipe,key,arm):
    one=arm=='one'
    p=Policy(key,dict(a=(16,4),b=(16,4 if one else 16),**({'c':(16,4)} if one else {})))
    while True:
        x=pipe.recv()
        if x is None:break
        a,da=p.draw(x@p.w['a'])
        pipe.send(a)
        if one:
            b,db=p.draw(x@p.w['b'])
            pipe.send(b)
            c,dc=p.draw(x@p.w['c'])
        else:
            b=pipe.recv()
            ix=np.arange(len(x)),b
            c,dc=p.draw((x@p.w['b']).reshape(-1,4,4)[ix])
        pipe.send(c)
        reward=pipe.recv()
        adv=(reward[:,None]-p.base)/len(x)
        g={'a':x.T@(da*adv)}
        if one:
            g.update(b=x.T@(db*adv),c=x.T@(dc*adv))
        else:
            grad=np.zeros((len(x),4,4),'f')
            grad[ix]=dc*adv
            g['b']=x.T@grad.reshape(len(x),16)
        p.update(g,reward)
    pipe.send(p.w)

def listener(pipe,key,arm):
    one=arm=='one'
    p=Policy(key,dict(q=(8,4),first=(4,4),answer=(8,48),bias=(8,4)))
    while True:
        obs=pipe.recv()
        if obs is None:break
        x,a=obs
        if not one:
            b,dq=p.draw(x@p.w['q']+p.w['first'][a])
            pipe.send(b)
        b,c=pipe.recv()
        z=(x@p.w['answer']).reshape(-1,12,4)
        ix=(np.arange(len(x))[:,None],np.column_stack([a,4+b,8+c]))
        y,dy=p.draw(z[ix].sum(1)+x@p.w['bias'])
        pipe.send(y)
        reward=pipe.recv()
        adv=(reward[:,None]-p.base)/len(x)
        grad=np.zeros_like(z)
        grad[ix]=(dy*adv)[:,None,:]
        g={'answer':x.T@grad.reshape(len(x),48),'bias':x.T@(dy*adv)}
        if arm=='talk':
            first=np.zeros_like(p.w['first'])
            np.add.at(first,a,dq*adv)
            g.update(q=x.T@(dq*adv),first=first)
        p.update(g,reward)
    pipe.send(p.w)
