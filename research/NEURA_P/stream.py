"""Finite object streams and model-assisted online dictionaries."""
import random, math
from collections import Counter

NORMAL = [(0,4),(0,8),(4,12),(8,16),(0,4),(0,8)]
STRESS = [(0,8),(8,16),(0,8),(0,16),(0,4),(0,4)]

def schedule(seed,stress=False):
    rng = random.Random(100*seed+int(stress))
    sensor = rng.sample(range(16),16)
    tags = set()
    def sample(ids):
        result = []
        for i in ids:
            tag = rng.getrandbits(64)
            assert tag not in tags
            tags.add(tag)
            result.append([i,tag])
        return result
    phases,seen = [],set()
    for lo,hi in STRESS if stress else NORMAL:
        active = list(range(lo,hi))
        order = active.copy()
        if stress:
            order += rng.choices(active,weights=[1/(i+1) for i in range(len(active))],k=16)
        rng.shuffle(order)
        new = sorted(set(active)-seen)
        seen.update(active)
        phases.append(dict(active=active,new=new,train=sample(order),dev=sample(sorted(seen)),
                           test=sample(sorted(seen)),tail=sample(order) if stress else []))
    return dict(sensor=sensor,phases=phases)

class Sender:
    def __init__(self,seed,arm,cap):
        self.r = random.Random(seed+305)
        self.arm,self.cap = arm,cap
        self.table = {}
        self.hash = [self.r.randrange(cap) for _ in range(16)]

    def teach(self,x):
        if self.arm=='fixed':
            self.table[x] = self.hash[x]
        elif x in self.table:
            self.table[x] = self.table.pop(x)
        elif self.arm=='random':
            self.table[x] = self.r.randrange(self.cap)
        elif len(self.table)<self.cap:
            self.table[x] = self.r.choice(sorted(set(range(self.cap))-set(self.table.values())))
        else:
            self.table[x] = self.table.pop(next(iter(self.table)))
        return self.table[x]

def run(data,seed,arm,cap,replay=0):
    sender = Sender(seed,arm,cap)
    decoder = [0]*16
    memory,occupied,previous = {},set(),{}
    results = []
    for phase in data['phases']:
        before = len(occupied)
        train = []
        def teach(i,x):
            m = i if arm=='identity' else sender.teach(x)
            assert 0<=m<cap
            decoder[m] = i
            occupied.add(m)
            train.append([i,m])
        for i,x in sorted(memory.items()):
            teach(i,x)
        for i,_ in phase['train']:
            x = data['sensor'][i]
            teach(i,x)
            if i<replay:memory[i]=x
        def emit(i):
            return i if arm=='identity' else sender.table.get(data['sensor'][i],0)
        def probe(split):
            return [[i,emit(i),decoder[emit(i)]] for i,_ in phase[split]]
        test = probe('test')
        code = {i:m for i,m,_ in test}
        hit = {i:int(i==y) for i,m,y in test}
        def score(ids):
            return sum(hit[i] for i in ids)/len(ids) if ids else None
        active,new = phase['active'],phase['new']
        counts = Counter(code[i] for i in active)
        entropy = sum(n/len(active)*math.log2(len(active)/n) for n in counts.values())
        growth = len(occupied)-before
        accuracy = score(active)
        old = sorted(set(code)-set(new))
        tail = probe('tail')
        metrics = dict(accuracy=accuracy,old=score(old),new=score(new),first=score(range(4)),
                       forgetting=1-score(range(4)),changes=sum(previous[i]!=code[i] for i in previous),
                       utility=accuracy-.02-.01*growth,teach_bits=8*len(train),
                       entropy=entropy,used=len(counts),growth=growth,occupied=len(occupied),
                       collisions=len(active)-len(counts),tail=sum(i==y for i,m,y in tail)/len(tail) if tail else None)
        results.append(dict(train=train,test=test,dev=probe('dev'),tail=tail,
                            table=list(sender.table.items()),decoder=decoder.copy(),metrics=metrics))
        previous=code
    return results

def execute(gate,seed):
    if gate==0:return [schedule(seed),schedule(seed,True)]
    plans = {1:[('adaptive',16,0),('random',16,0),('fixed',4,0),('fixed',16,0),('identity',16,0)],
             2:[('adaptive',8,n) for n in (0,2,4)],
             5:[('adaptive',8,0),('fixed',4,0)]}
    data = schedule(seed,gate==5)
    return {f'{a}{k}_{r}':run(data,seed,a,k,r) for a,k,r in plans[gate]}
