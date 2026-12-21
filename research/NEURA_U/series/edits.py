"""Fit edit rules using familiar referents and select one size on development."""
from itertools import product,combinations
import numpy as np

def key(a,b):
    if a//8==b//8 and a!=b:return f'y{a%8}{b%8}'
    if a%8==b%8 and a!=b:return f'x{a//8}{b//8}'

def apply(x,rule):
    z=x.copy()
    if rule:
        for i,v in rule:z[i]=v
    return z

def fit(train,dev,packets):
    rules=[]
    groups={}
    for a,b in product(train,repeat=2):
        k=key(a,b)
        if k:groups.setdefault(k,[]).append((packets[a],packets[b]))
    for n in (1,2,3):
        table={}
        choices=[list(zip(pos,values)) for pos in combinations(range(3),n) for values in product(range(4),repeat=n)]
        for k,examples in groups.items():
            a,b=map(np.array,zip(*examples))
            edits=np.broadcast_to(a,(len(choices),*a.shape)).copy()
            for i,rule in enumerate(choices):
                for pos,value in rule:edits[i,:,pos]=value
            hits=(edits==b).all(2).sum(1)
            changes=(edits!=a).sum((1,2))
            table[k]=choices[int(np.lexsort((np.arange(len(choices)),changes,-hits))[0])]
        score=sum(int(np.array_equal(apply(packets[a],table[k]),packets[b]))
                  for a,b in product(train,dev) if (k:=key(a,b)) in table)
        rules.append(dict(size=n,hits=score,table=table))
    return max(rules,key=lambda r:r['hits'])
