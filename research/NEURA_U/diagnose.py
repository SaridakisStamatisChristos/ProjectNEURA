"""Exploratory supervised check on familiar targets only. No updates to agents."""
import numpy as np
from pathlib import Path
import json
from pilot import batch
from policy import features
from world import render

def probe(s):
    targets=np.array(json.loads(Path('../NEURA_V/manifest.json').read_text())[str(s)]['train'])
    labels=np.tile(targets,200)
    x=features(render(labels,np.random.default_rng([s,192])))
    w=np.linalg.solve(x.T@x+.1*np.eye(72),x.T@np.eye(64)[labels])
    u=v=0
    for j in range(26):
        t,tray,image,items=batch(s,2,j,targets,min(100,2560-100*j))
        pred=(features(image)@w).argmax(1)
        u+=sum(pred==t)
        # Privileged target ID sent on a lossless six-bit wire.
        decoded=(features(items)@w).reshape(len(t),64,64)
        act=decoded[np.arange(len(t)),:,t].argmax(1)
        v+=sum(tray[np.arange(len(t)),act]==t)
    return int(u),int(v)
if __name__=='__main__':
    for s in range(14001,14006):print(s,*probe(s))
