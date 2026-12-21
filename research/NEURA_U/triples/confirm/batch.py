import sys
sys.path.insert(0,'triples')
import learn,world3
from pathlib import Path
import numpy as np,json,hashlib
seeds=range(14551,14581)
root=Path('triples/confirm/data')
learn.root=root
world3.seeds=seeds

def seal():
    return world3.seal(Path('triples/confirm/manifest.json'))

if __name__=='__main__':
    bank=seal()
    root.mkdir(exist_ok=True)
    for s in map(int,sys.argv[1:]):
        assert s in seeds
        for k in ('3','whole'):
            if not (root/f'{s}-{k}.npz').exists():learn.fit(s,k,bank,200000)
