import numpy as np
from models import population

def isolated(c):
    while True:
        buf=c.recv_bytes(8)
        if not buf:return
        rng=np.random.default_rng(int.from_bytes(buf,'big'))
        candidates=[rng.permutation(8).tolist() for _ in range(8)]
        locked={}
        for _ in range(64):
            m=c.recv_bytes(1)[0]
            y=locked[m] if m in locked else candidates[m][0]
            c.send_bytes(bytes([y]))
            reward=c.recv_bytes(1)[0]
            assert reward in (0,1)
            if reward:locked[m]=y
            elif m not in locked:
                candidates[m].pop(0)
                if not candidates[m]:candidates[m]=rng.permutation(8).tolist()
            c.send_bytes(bytes([locked.get(i,candidates[i][0]) for i in range(8)]))

def read(c,n):
    if not c.poll(15):raise TimeoutError()
    return np.frombuffer(c.recv_bytes(n),dtype=np.uint8).astype(int)

def fit(m,t):
    count=np.zeros((8,8),int)
    np.add.at(count,(m,t),1)
    return np.where(count.sum(1)>0,count.argmax(1),np.arange(8))

def rank(a,b):
    order=lambda x:np.argsort(-np.bincount(x,minlength=8),kind='stable')
    result=np.empty(8,int)
    result[order(a)]=order(b)
    return result

def adapt(seed,source,home,decoder,c):
    rng=np.random.default_rng(seed)
    passive=rng.integers(8,size=64)
    active=np.tile(rng.permutation(8),8)
    result={'P':passive,'A':active}
    for key,ids in [('P',passive),('A',active)]:
        tokens=source[8*(np.arange(64)//8)+ids]
        result[key+'wire']=tokens
        result[key+'label']=home[ids]
        for n in (1,4,8,16,32,64):
            result[key+str(n)]=fit(tokens[:n],home[ids[:n]])
    c.send_bytes((seed+1).to_bytes(8,'big'))
    log=[]
    for h,(x,m) in enumerate(zip(passive,result['Pwire']),1):
        c.send_bytes(bytes([m]))
        y=read(c,1)[0]
        ok=int(decoder[y]==x)
        c.send_bytes(bytes([ok]))
        state=read(c,8)
        log.append([m,y,ok])
        if h in (1,4,8,16,32,64):result['R'+str(h)]=state
    result['log']=np.array(log)
    return result

def run(s,c):
    d=population(s)
    for i in range(10):
        for j in range(5):
            seed=s*1000+10*i+j
            rng=np.random.default_rng(seed+300)
            home=d[f'home{j}']
            res=adapt(seed,d[f'anchor{i}'],home,d[f'dec{j}'],c)
            src=rng.permutation(d[f'clean{i}'])
            tgt=rng.permutation(home)
            res.update(identity=np.arange(8),random=rng.permutation(8),
                       src=src,tgt=tgt,unpaired=rank(src,tgt))
            for k,v in res.items():d[f'{i}_{j}_{k}']=v
    return d
