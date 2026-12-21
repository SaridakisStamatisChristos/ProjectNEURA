"""Evaluator-only event construction and fixed pixel preprocessing."""
import numpy as np
from itertools import permutations, product
from pathlib import Path
import json,hashlib
PILOT=range(15001,15006)
CONFIRM=range(15101,15131)
E=np.array([(a,b,v) for a,b in permutations(range(5),2) for v in range(4)])
INDEX={tuple(row):i for i,row in enumerate(E)}
REV=np.array([INDEX[b,a,v] for a,b,v in E])
GLYPHS=np.array([[1,0,1,0,1,0,1,0,1],[0,1,0,1,1,1,0,1,0],
 [1,1,1,0,1,0,0,1,0],[1,0,0,1,0,0,1,1,1],[1,1,1,1,0,1,1,1,1]],'u1').reshape(5,3,3)

def split(s):
    r=np.random.default_rng([s,1])
    pos=r.permutation(5)
    verbs=r.permutation(4)
    a,b,v=E.T
    flag=np.isin((pos[a]-pos[b])%5,[1,4])==(verbs[v]<2)
    return np.flatnonzero(flag),np.flatnonzero(~flag)

def table(ids):
    out=np.full((80,6),-1,int)
    for i in ids:
        a,b,v=E[i]
        alt,=[j for j in ids if E[j,0]==a and E[j,1]==b and j!=i]
        u,=[j for j in ids if E[j,0]==a and E[j,2]==v and j!=i]
        w,=[j for j in ids if E[j,1]==b and E[j,2]==v and j!=i]
        out[i]=[i,REV[i],alt,REV[alt],u,w]
    return out

def trials(s,ids,n,kind,salt):
    r=np.random.default_rng([s,salt])
    t=np.tile(ids,n//len(ids)) if salt!=2 else r.choice(ids,n)
    choices=table(ids)[t]
    a=choices[:,:4].copy()
    if kind=='mixed':
        a[:,3]=choices[np.arange(n),r.integers(4,6,n)]
    return t,r.permuted(a,axis=1).astype('u1')

def render(ids,flip,dx=0,dy=0,skin=0):
    # Three frames. A bright pulse travels from one glyph to another along a lane.
    a,b,v=E[np.asarray(ids).ravel()].T
    n=len(a)
    swap=np.broadcast_to(flip,n)
    z=np.zeros((n,3,11,21),'u1')
    for right in (0,1):
        active=(swap==right)
        glyph=GLYPHS[np.where(active,a,b)]
        light=np.where(active[:,None],[210,110,70],[70,110,210])
        if skin:light=np.where(active[:,None],[190,120,85],[85,120,190])
        x=dx+2+14*right
        z[:,:,4+dy:7+dy,x:x+3]=light[:,:,None,None]*glyph[:,None]
    for j in range(3):
        z[np.arange(n),j,dy+np.array([2,4,6,8])[v],dx+10+(j-1)*np.where(swap,-4,4)]=255
    return z

def pixels(z):
    # Center on pulse in middle frame. Pool left and right with equal weights.
    n=len(z)
    y,x=np.unravel_index(z[:,1].reshape(n,-1).argmax(1),(11,21))
    # All glyphs occupy three rows. Recover vertical displacement from the top.
    top=((z[:,1]>0)&(z[:,1]<255)).any(2).argmax(1)
    crops=[]
    for offset in (-8,6):
        c=z[np.arange(n)[:,None,None],:,top[:,None,None]+np.arange(3)[:,None],x[:,None,None]+offset+np.arange(3)]
        crops.append(np.where(c>=160,1.,np.where(c>=100,.5,0.)).reshape(n,27))
    lane=np.eye(9)[y-top+4]
    return np.column_stack([crops[0]+crops[1],abs(crops[0]-crops[1]),lane,lane]).astype('f')

def bank():
    return pixels(render(np.arange(80),False))

def seal():
    d={str(s):hashlib.sha256(np.concatenate(split(s)).astype('u1').tobytes()).hexdigest() for s in [*PILOT,*CONFIRM]}
    p=Path('manifest.json')
    if not p.exists():p.write_text(json.dumps(d,indent=2)+'\n')
    assert json.loads(p.read_text())==d
