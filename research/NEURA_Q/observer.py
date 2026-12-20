"""Independent state reconstruction from ordered observer records."""
import random,itertools,math
from collections import Counter
import numpy as np
I=range(12)
W=range(4)
def rand(s,i):return random.Random(10000*s+i)
def setup(raw):
    result={}
    for name,(net,group,events) in raw.items():
        assert sorted(map(len,net))==dict(complete=[11]*12,ring=[2]*12,small=[2]*6+[3]*6,
                                           cluster=[5]*10+[6]*2,isolate=[5]*12)[name]
        for i in I:
            assert i not in net[i] and len(net[i])==len(set(net[i]))
            assert all(i in net[j] for j in net[i])
        reached={group[0]}
        for _ in I:reached.update(j for i in list(reached) for j in net[i])
        assert reached==(set(group) if name=='isolate' else set(I))
        assert len(events)==480 and Counter(a for a,b,x in events)==dict.fromkeys(I,40)
        assert all(b in net[a] and x in W for a,b,x in events)
        result[name]=[sum(map(len,net))//2,len(reached)]
    return result

def census(states,group,met,new):
    a=np.asarray(states)
    assert a.shape==(12,4) and all(sorted(p)==list(W) for p in states)
    # Inverse receiver succeeds iff the two permutations agree on that referent.
    matrix=(a[:,None,:]==a[None,:,:]).mean(2)
    assert all(sum(p.index(0)==x for x in W)==1 for p in states)
    mask=~np.eye(12,dtype=bool)
    idx=np.array([i in group for i in I])
    within=idx[:,None]==idx[None,:]
    receiver=matrix[mask].reshape(12,11).mean(1)
    unseen=[matrix[i,j] for i in I for j in I if i!=j and (i,j) not in met]
    counts=Counter(map(tuple,states))
    return dict(matrix=matrix.tolist(),accuracy=float(matrix[mask].mean()),
        within=float(matrix[within&mask].mean()),across=float(matrix[~within].mean()),
        minority=float(receiver[:3].mean()),majority=float(receiver[3:].mean()),
        agent=receiver.tolist(),quartiles=np.percentile(receiver,[0,25,50,75,100]).tolist(),
        failures=int((receiver<.5).sum()),distinct=len(counts),
        diversity=-sum(n/12*math.log2(n/12) for n in counts.values()),
        newcomer=float(receiver[new].mean()) if new else None,
        unseen=float(np.mean(unseen)) if unseen else None,unseen_pairs=len(unseen))

def distance(a,b,exclude=()):
    values=[x!=y for i in I if i not in exclude for x,y in zip(a[i],b[i])]
    return sum(values)/len(values) if values else None

def assess(g,s,name,record):
    seed=s+100000*(g==5)
    topo,mode,rate,arch=record['plan']
    labels=record['labels']
    assert labels==(rand(seed,2).sample(W,4) if g==5 and name!='equiv' else list(W))
    order=rand(seed,1).sample(I,12)
    group=order[:6]
    assert record['group']==group
    birth=rand(seed,3).sample(I,12)
    state,counts,prng={},{},{}
    stages=[]
    met=set()
    assert len(record['stages'])==4
    for t,st in enumerate(record['stages']):
        new=st['born']
        assert new==(list(I) if t==0 else birth[(t-1)*rate:t*rate])
        met={(a,b) for a,b in met if a not in new and b not in new}
        for i in new:
            prng[i]=random.Random(seed*1000+t*100+i)
            state[i]=dict(zip(labels,prng[i].sample(W,4)))
            counts[i]=Counter()
        def codes():return [[state[i][x] for x in W] for i in I]
        assert codes()==st['before']
        start=census(st['before'],group,met,new)
        net=st['network']
        contact=topo=='split' and (t<2 or mode=='isolated')
        assert net==('isolate' if contact else 'complete' if topo=='split' else topo)
        rule='teach' if contact else mode
        def linked(a,b):
            i,j=sorted((order.index(a),order.index(b)))
            if i==j:return False
            if net=='complete':return True
            if net in ('ring','small'):return j-i in (1,11) or (net=='small' and i<3 and i%2==0 and j-i==6) or (net=='small' and (i,j)==(4,10))
            return i//6==j//6 or (net=='cluster' and (i,j)==(0,6))
        neighbors=[[j for j in I if linked(i,j)] for i in I]
        send,recv,task,bias=[rand(seed,t*10+j) for j in (10,11,12,13)]
        senders=sum((send.sample(I,12) for _ in range(40)),[])
        noise=rand(seed,100+t)
        hits=bits=0
        opp=[0]*12
        assert len(st['events'])==480
        for n,(a,b,x,m,z,y,f) in enumerate(st['events']):
            assert a==senders[n] and b==recv.choice(neighbors[a])
            expected=labels[task.randrange(4)]
            if arch==3 and a<3 and bias.randrange(2):expected=0
            assert expected==x and state[a][x]==m
            assert z==(noise.sample(W,4)[m] if rule=='shuffle' else noise.randrange(4) if rule=='random' else m)
            assert y in W and state[b][y]==z
            met.update([(a,b),(b,a)])
            opp[b]+=1
            hits+=int(y==x)
            bits+=4
            if rule=='frozen':
                assert f is None
                continue
            if rule=='strict' or (rule=='mixed' and n%24>=12):
                assert f==int(y==x)
                bits+=1
                if f:continue
                target=prng[b].choice(sorted(set(W)-{y}))
            else:
                assert f==x
                bits+=2
                target=x
            if arch and b<3:
                counts[b][target,z]+=3 if arch>1 and target==0 else 1
                winner=min(itertools.permutations(W),key=lambda p:-sum(counts[b][j,p[j]] for j in W))
                state[b]=dict(enumerate(winner))
            else:
                state[b][y]=state[b][target]
                state[b][target]=z
        assert codes()==st['after']
        end=census(st['after'],group,met,new)
        edge=[end['matrix'][i][j] for i in I for j in neighbors[i]]
        non=[end['matrix'][i][j] for i in I for j in I if j!=i and j not in neighbors[i]]
        end.update(edge=sum(edge)/len(edge),nonedge=sum(non)/len(non) if non else None,
                   reward=hits/480,bits=bits,opportunities=opp,low=min(opp),high=max(opp),
                   drift=distance(st['before'],st['after']),zero=start['accuracy'],
                   newcomer_zero=start['newcomer'],turnover_loss=stages[-1]['accuracy']-start['accuracy'] if t else None,
                   survivor_drift=distance(record['stages'][t-1]['after'],st['after'],new) if t else None,
                   since_split=distance(record['stages'][1]['after'],st['after']) if t>=2 else None,
                   initial_matrix=start['matrix'])
        stages.append(end)
    return dict(stages=stages,convergence=next((i+1 for i,v in enumerate(stages) if v['accuracy']>=.9),5))

def cross(g,raw):
    if g==1:
        assert all([e[::2][:2] for e in st['events']]==[e[::2][:2] for e in raw['complete']['stages'][t]['events']]
                   for arm in raw.values() for t,st in enumerate(arm['stages']))
    if g==3:
        assert all(v['stages'][:2]==raw['teach']['stages'][:2] for v in raw.values())
    if g==5:
        r=raw['complete']
        for left,right in zip(r['stages'],raw['equiv']['stages']):
            for e,h in zip(left['events'],right['events']):
                a,b,x,m,z,y,f=h
                assert e==[a,b,r['labels'][x],m,z,r['labels'][y],r['labels'][f]]
