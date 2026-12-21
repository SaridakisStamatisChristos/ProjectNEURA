from pathlib import Path
import json,sys,numpy as np
from vision import aligned,reference
sys.path[:0]=['.','../NEURA_V']
from split import split,commitment
from world import render

def seal(seeds,path):
    entries={}
    for s in seeds:
        parts=split(s)
        assert sorted(np.concatenate(parts))==list(range(64))
        for a,k in zip(parts,[5,1,2],strict=True):
            for v in [a//8,a%8]:assert all(np.bincount(v,minlength=8)==k)
        entries[s]=dict(train=parts[0].tolist(),sha256=commitment(parts))
    text=json.dumps(entries,indent=1)+'\n'
    if not path.exists():path.write_text(text)
    assert path.read_text()==text
if __name__=='__main__':
    seal(range(14201,14206),Path('p02/manifest.json'))
    ids=np.tile(np.arange(64),1000)
    x=render(ids,np.random.default_rng(99))
    a=aligned(x)
    assert np.array_equal(a,reference(x))
    assert np.array_equal(a,a[ids])
    assert len(np.unique(a[:64],axis=0))==64
    print('64000 renderings passed reference, invariance and distinction checks')
