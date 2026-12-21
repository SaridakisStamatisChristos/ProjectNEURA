"""Private recurrent policies with local REINFORCE updates."""
import numpy as np

def features(images):
    # Fixed local two-by-two mean and diagonal contrast filters.
    x=images.reshape(-1,12,12).astype('f')/255
    a=x[:,::2,::2]+x[:,1::2,1::2]
    b=x[:,::2,1::2]+x[:,1::2,::2]
    return np.concatenate([(a+b)/4,(a-b)/2],axis=1).reshape(len(x),72)

class Agent:
    def __init__(self,role,key):
        self.role=role
        self.rng=np.random.default_rng(key)
        shapes=dict(image=(72,32),rec=(32,32),token=(4,32))
        if role=='sender':shapes['out']=(32,4)
        self.w={k:(self.rng.normal(size=s)/np.sqrt(s[0])).astype('f') for k,s in shapes.items()}
        self.m={k:np.zeros_like(v) for k,v in self.w.items()}
        self.v={k:np.zeros_like(v) for k,v in self.w.items()}
        self.base=0.
        self.step=0

    def choose(self,logits,train):
        p=np.exp(logits-logits.max(1,keepdims=True))
        p/=p.sum(1,keepdims=True)
        if train:
            y=(self.rng.random((len(p),1))>p.astype(float).cumsum(1)).sum(1).clip(max=p.shape[1]-1)
        else:y=p.argmax(1)
        p[np.arange(len(y)),y]-=1
        return y,-p

    def act(self,obs,train):
        w=self.w
        self.states=[]
        if self.role=='sender':
            self.x=features(obs['image'])
            h=np.tanh(self.x@w['image'])
            self.states.append(h)
            tokens=[]
            self.d=[]
            for j in range(3):
                y,g=self.choose(h@w['out'],train)
                tokens.append(y)
                self.d.append(g)
                if j<2:
                    h=np.tanh(h@w['rec']+w['token'][y])
                    self.states.append(h)
            self.wire=np.column_stack(tokens).astype('u1')
            return self.wire
        self.wire=obs['wire']
        self.x=features(obs['tray'])
        self.items=np.tanh(self.x@w['image']).reshape(len(self.wire),64,32)
        h=np.zeros((len(self.wire),32),'f')
        self.states.append(h)
        for t in self.wire.T:
            h=np.tanh(h@w['rec']+w['token'][t])
            self.states.append(h)
        y,self.d=self.choose(np.einsum('bij,bj->bi',self.items,h),train)
        return y

    def gradient(self,reward):
        w=self.w
        g={k:np.zeros_like(v) for k,v in w.items()}
        adv=(reward[:,None]-self.base)/len(reward)
        s=self.states
        sender=self.role=='sender'
        if sender:dh=np.zeros_like(s[0])
        else:
            dz=self.d*adv
            dh=np.einsum('bi,bij->bj',dz,self.items)
            di=dz[:,:,None]*s[-1][:,None,:]*(1-self.items**2)
            g['image']=self.x.T@di.reshape(-1,32)
        for j in reversed(range(len(s))):
            if sender:
                dz=self.d[j]*adv
                g['out']+=s[j].T@dz
                dh+=dz@w['out'].T
            if j:
                da=dh*(1-s[j]**2)
                g['rec']+=s[j-1].T@da
                np.add.at(g['token'],self.wire[:,j-1],da)
                dh=da@w['rec'].T
            elif sender:g['image']=self.x.T@(dh*(1-s[0]**2))
        return g

    def learn(self,reward):
        g=self.gradient(reward)
        norm=np.sqrt(sum(np.sum(x*x) for x in g.values()))
        assert np.isfinite(norm)
        self.step+=1
        self.base=.95*self.base+.05*float(reward.mean())
        for k,x in g.items():
            x=x/max(1.,norm)
            self.m[k]=.9*self.m[k]+.1*x
            self.v[k]=.999*self.v[k]+.001*x*x
            self.w[k]+=.003*(self.m[k]/(1-.9**self.step))/(np.sqrt(self.v[k]/(1-.999**self.step))+1e-8)

def worker(pipe,role,key):
    agent=Agent(role,key)
    while True:
        task,data=pipe.recv()
        if task=='finish':
            pipe.send(agent.w)
            break
        if task=='reward':
            agent.learn(data)
        else:
            pipe.send(agent.act(data,task=='train'))
    pipe.close()
