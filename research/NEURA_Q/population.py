"""Finite permutation naming game. Agents never receive peer state."""
import itertools
import multiprocessing as mp
import random

N=12
IDS=range(N)
WORDS=range(4)
PERMS=list(itertools.permutations(WORDS))
TOPO=('complete','ring','cluster','small')
def rng(seed,stream):
    return random.Random(seed*10000+stream)

def graph(seed,name):
    order=rng(seed,1).sample(IDS,N)
    edges=set()
    for i,j in itertools.combinations(IDS,2):
        same=i//6==j//6
        cycle=j-i in (1,11)
        if (name=='complete' or (name=='ring' and cycle)
            or (name=='small' and (cycle or (i,j) in ((0,6),(2,8),(4,10))))
            or (name=='cluster' and (same or (i,j)==(0,6)))
            or (name=='isolate' and same)):
            edges.add((order[i],order[j]))
    return [sorted(b if a==i else a for a,b in edges if i in (a,b)) for i in IDS],order[:6]

def schedule(seed,stage,topo,skew,labels):
    net,_=graph(seed,topo)
    order,neighbor,task,bias=[rng(seed,10*stage+i) for i in range(10,14)]
    for turn in range(40):
        for a in order.sample(IDS,N):
            b=neighbor.choice(net[a])
            x=labels[task.randrange(4)]
            if skew and a<3 and bias.randrange(2):x=0
            yield a,b,x

class Agent:
    def __init__(self,key,labels,arch=0):
        self.random=random.Random(key)
        code=self.random.sample(WORDS,4)
        self.code=[code[labels.index(i)] for i in WORDS]
        self.counts=[[0]*4 for _ in WORDS]
        self.arch=arch

    def send(self,x):return self.code[x]
    def listen(self,m):return self.code.index(m)
    def learn(self,m,kind,value):
        y=self.listen(m)
        if kind=='reward':
            if value:return
            x=self.random.choice([i for i in WORDS if i!=y])
        elif kind=='teach':
            x=value
            if self.arch:
                self.counts[x][m]+=3 if self.arch>=2 and x==0 else 1
                self.code=list(max(PERMS,key=lambda p:sum(self.counts[i][p[i]] for i in WORDS)))
                return
        else:return
        self.code[x],self.code[y]=self.code[y],self.code[x]

def worker(conn):
    # Only initialization, own observation, token, scalar reward and observer queries.
    while True:
        msg=conn.recv_bytes(8)
        op=msg[0]
        if op==0:return
        if op==1:
            agent=Agent(int.from_bytes(msg[1:],'big'),list(WORDS))
            reply=bytes(agent.code)
        elif op==2:reply=bytes([agent.send(msg[1])])
        elif op==3:
            token=msg[1]
            reply=bytes([agent.listen(token)])
        elif op==4:
            assert msg[1] in (0,1)
            agent.learn(token,'reward',msg[1])
            reply=b''
        elif op==5:reply=bytes(agent.code)
        else:raise ValueError(op)
        conn.send_bytes(reply)

class Workers:
    def __enter__(self):
        self.items=[]
        ctx=mp.get_context('spawn')
        for _ in IDS:
            parent,child=ctx.Pipe()
            proc=ctx.Process(target=worker,args=(child,))
            proc.start()
            child.close()
            self.items.append((proc,parent))
        return self
    def ask(self,i,buf):
        c=self.items[i][1]
        c.send_bytes(buf)
        if not c.poll(30):raise TimeoutError(i)
        return list(c.recv_bytes(4))
    def __exit__(self,*args):
        for proc,c in self.items:
            if proc.is_alive():c.send_bytes(bytes([0]))
            c.close()
        for proc,c in self.items:
            proc.join(5)
            if proc.is_alive():proc.terminate()
            proc.join()
            assert proc.exitcode==0

def plans(g):
    if g==1:return {t:(t,'teach',0,0) for t in TOPO}
    if g==2:return {m:('complete',m,3,0) for m in ['strict','teach','mixed','shuffle','frozen']}
    if g==3:return {m:('split',m,0,0) for m in ['teach','frozen','isolated']}
    if g==4:return {m:('complete','teach',3,i) for i,m in enumerate(['common','counts','weighted','skew'])}
    if g==5:
        return {**plans(1),**{f'change{k}':('complete','teach',k,0) for k in (1,3,4)},
                **{m:('complete',m,3,0) for m in ('frozen','random','shuffle')},
                **{'contact_'+m:('split',m,0,0) for m in ('teach','isolated','shuffle')},
                'skew':('complete','teach',4,3),'equiv':('complete','teach',0,0)}
    raise ValueError(g)

def run(g,s,name,plan,pool):
    topo,mode,rate,arch=plan
    seed=s+100000*(g==5)
    labels=rng(seed,2).sample(WORDS,4) if g==5 and name!='equiv' else list(WORDS)
    order=rng(seed,3).sample(IDS,N)
    agents=[None]*N
    strict=mode=='strict'
    def snapshot():
        return [pool.ask(i,bytes([5])) if strict else agents[i].code.copy() for i in IDS]
    stages=[]
    for t in range(4):
        born=list(IDS) if not t else order[(t-1)*rate:t*rate]
        for i in born:
            key=seed*1000+100*t+i
            if strict:pool.ask(i,bytes([1])+key.to_bytes(4,'big'))
            else:agents[i]=Agent(key,labels,arch if i<3 else 0)
        before=snapshot()
        network=('isolate' if t<2 or mode=='isolated' else 'complete') if topo=='split' else topo
        rule='teach' if topo=='split' and (t<2 or mode=='isolated') else mode
        noise=rng(seed,100+t)
        events=[]
        for n,(a,b,x) in enumerate(schedule(seed,t,network,arch==3,labels)):
            kind=('reward' if rule=='strict' or (rule=='mixed' and n//12%2) else
                  'none' if rule=='frozen' else 'teach')
            m=pool.ask(a,bytes([2,x]))[0] if strict else agents[a].send(x)
            z=noise.sample(WORDS,4)[m] if rule=='shuffle' else noise.randrange(4) if rule=='random' else m
            assert 0<=z<4 and 0<=m<4
            y=pool.ask(b,bytes([3,z]))[0] if strict else agents[b].listen(z)
            assert 0<=y<4
            feedback=int(y==x) if kind=='reward' else x if kind=='teach' else None
            if strict:pool.ask(b,bytes([4,feedback]))
            else:agents[b].learn(z,kind,feedback)
            events.append([a,b,x,m,z,y,feedback])
        stages.append(dict(born=born,network=network,before=before,after=snapshot(),events=events))
    return dict(plan=plan,labels=labels,group=graph(seed,'isolate')[1],stages=stages)

def setup(s):
    agents=[Agent(s*1000+i,list(WORDS)) for i in IDS]
    assert len({id(a.random) for a in agents})==12
    old=[a.code.copy() for a in agents]
    agents[0].learn((agents[0].send(0)+1)%4,'teach',0)
    assert old[0]!=agents[0].code and old[1:]==[a.code for a in agents[1:]]
    agents[1]=Agent(s*1000+101,list(WORDS))
    assert old[2:]==[a.code for a in agents[2:]]
    result={}
    for topo in (*TOPO,'isolate'):
        net,group=graph(s,topo)
        events=list(schedule(s,0,topo,False,list(WORDS)))
        assert events==list(schedule(s,0,topo,False,list(WORDS)))
        result[topo]=[net,group,events]
    return result
