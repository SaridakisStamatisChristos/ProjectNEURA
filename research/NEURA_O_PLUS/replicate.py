"""Independent finite optimizer and scalar simulator for O+7."""
import itertools,random,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'NEURA_O'))
import o3_exposure as physical

def sample(r,test,v):
    for label in range(4):
        for _ in range(128 if test else 64):
            cell = 0
            for bit in (2,1):
                m,n = [r.uniform(1,1.35) if test else r.uniform(.45,.8) for _ in range(2)]
                c = (1 if bit&label else -1)*(r.uniform(.7,.9) if test else r.uniform(.2,.6))
                mixed = (m+2*c+n,m-n,m-n,m-2*c+n)
                obs = [a/2+r.gauss(0,.02) for a in mixed]+[r.gauss(0,1) for _ in range(2)]
                cell = 2*cell+int(sum(a*b for a,b in zip(obs,v))>0)
            yield cell,label

def replicate(seed,out):
    base = seed+100
    models = physical.fit_all({s:physical.world(base,s) for s in ('old_train','new_train')})
    coef = (models['W']+models['C128'])[2:]
    v = coef[:6,1]+coef[6:,0]
    v /= np.linalg.norm(v)
    r = random.Random(seed)
    train = list(sample(r,False,v))
    codes = list(itertools.product(range(4),repeat=4))
    r.shuffle(codes)
    best = -1
    for code in codes:
        counts = np.zeros((4,4,4),int)
        for cell,label in train:
            for q in range(4):
                counts[code[cell],q,label^q] += 1
        reward = counts.max(2).sum()
        if reward>best:
            best,encoder,decoder = reward,code,counts.argmax(2)
    test = list(sample(r,True,v))
    hits = sum(decoder[encoder[cell],q]==label^q for cell,label in test for q in range(4))
    np.savez_compressed(out/f'{seed}.npz',v=v,train=train,test=test,encoder=encoder,decoder=decoder)
    return float(hits/(4*len(test)))
