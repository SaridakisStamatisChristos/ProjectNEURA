"""Count bases using equality masks. Check greedy choices by explicit actions."""
from itertools import product, permutations, combinations
from collections import Counter
import math
import numpy as np
assert __debug__
points=list(product(range(4),repeat=3))
# Four observations allow one repeat or none per coordinate.
def identifies(rows):
    used=set()
    for col in zip(*rows):
        if len(set(col))<3:return False
        key=tuple(i for i,(a,b) in enumerate(combinations(col,2)) if a==b)
        if key in used:return False
        used.add(key)
    return True
count=sum(map(identifies,combinations(points,4)))
assert count==120960==7*6*5*24**2
print('L',count,math.comb(64,4))
# Restrict all group elements directly, without factorial stabilizer formula.
perms=list(permutations(range(4)))
symbols=np.array(list(product(perms,repeat=3)),dtype=np.int8)
states=np.array(points,dtype=np.int8)
action=np.vstack([sum(4**(2-i)*symbols[:,i,states[:,j]] for i,j in enumerate(order)) for order in permutations(range(3))])
assert action.shape==(82944,64) and len(np.unique(action,axis=0))==82944
fixed=action==np.arange(64)
def costs(ids):
    alive=fixed[:,ids].all(1)
    return fixed[alive].sum(0)
assert set(costs([]))=={1296}
assert Counter(costs([0]).tolist())=={1296:1,144:9,48:54}
for b,expected in [(5,{16:24,24:12}),(21,{16:12,24:24})]:
    v=costs([0,b])
    assert min(v)==4
    hist=Counter(int(sum(costs([0,b,c])==1)) for c in np.flatnonzero(v==4))
    assert hist==expected
    print('M1',points[b],dict(hist))
pool=[i for i,(x,y,z) in enumerate(points) if min(x,y)<2]
ids=[]
for k in range(4):
    v=costs(ids)
    ids.append(min((i for i in pool if i not in ids),key=lambda i:v[i]))
assert ids==[0,5,18,8] and fixed[:,ids].all(1).sum()==2
print('48 counterexample',ids)
for k in (1,2,4,8):
    best=max(len(set(code)) for code in product(range(k),repeat=4))
    assert best==min(4,k)
assert sum(sum(i==j for i,j in enumerate(p)) for p in permutations(range(8)))==40320
print('O+ and S finite controls passed')
