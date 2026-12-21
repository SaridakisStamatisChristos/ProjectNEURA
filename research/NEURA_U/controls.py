from pathlib import Path
import sys,json
import numpy as np
from world import T,packet,score,observe,render
sys.path.insert(0,'../NEURA_V')
from split import split,commitment

def ref(tray,t):
    return np.array([list(row).index(x) for row,x in zip(tray,t,strict=True)])

def reject(fn):
    try:fn()
    except (ValueError,AssertionError):return
    raise AssertionError('bad input accepted')

def run():
    assert __debug__
    records={}
    ids=np.arange(64)
    wire=np.array([[i//16,i//4%4,i%4] for i in ids],dtype='u1')
    assert np.array_equal(packet(wire,64)@[16,4,1],ids)
    for bad in (wire[:,:2],wire[:,0],wire.astype(float),wire+4):
        reject(lambda:packet(bad,64))
    imgs=render(ids,np.random.default_rng(42))
    reject(lambda:observe('sender',dict(image=imgs,target=ids),64))
    reject(lambda:observe('receiver',dict(tray=np.broadcast_to(imgs,(64,64,12,12)),wire=wire,answer=ids),64))
    # Enumerate every orientation and normalize the bounding box and light.
    seen={}
    for i,t in enumerate(T):
        for tilt in [-1,0,1]:
            a=np.zeros((8,10),int)
            for j,row in enumerate(t):
                k=1+tilt*(1 if j>=4 else -1)
                a[j,k:k+8]=row
            b=a[a.any(1)][:,a.any(0)]
            key=(b.shape,b.tobytes())
            assert seen.setdefault(key,i)==i
    for s in [*range(14001,14006),*range(14101,14131)]:
        parts=split(s)
        r=np.random.default_rng([s,0])
        x,y=r.permutation(8),r.permutation(8)
        for group,part in enumerate(parts):
            expected=[i for i in ids if (x[i//8]-y[i%8])%8 in (range(3,8),[2],[0,1])[group]]
            assert list(part)==expected
            for col in (part//8,part%8):assert all(np.bincount(col,minlength=8)==[5,1,2][group])
        assert sorted(np.concatenate(parts))==list(ids)
        train,dev,test=parts
        memory={tuple(wire[i]):i for i in train}
        for subset,hits in [(train,40),(test,0)]:
            assert sum(memory.get(tuple(wire[i]),train[0])==i for i in subset)==hits
            # Fixed tray for all targets, any single listener selection.
            assert max(sum(i==j for j in subset) for i in ids)==1
        tray=r.permuted(np.tile(ids,(64,1)),axis=1)
        for view in (tray,tray[:,::-1]):
            action=ref(view,ids)
            assert score(view,ids,action).sum()==64
            assert np.array_equal(action,(view==(wire@[16,4,1])[:,None]).argmax(1))
            table=np.array([score(view,ids,np.full(64,k)) for k in ids])
            assert np.array_equal(table,np.eye(64)[action].T)
            assert table.mean()==1/64
            def replay(a):
                assert np.array_equal(a,ref(view,ids))
            replay(action)
            reject(lambda:replay((action+1)%64))
        records[s]=dict(train=train.tolist(),sha256=commitment(parts))
    assert len({v['sha256'] for v in records.values()})==35
    data=json.dumps(records,indent=1)+'\n'
    path=Path('../NEURA_V/manifest.json')
    if '--create' in sys.argv and not path.exists():path.write_text(data)
    assert path.read_text()==data
    print('PASS 35 splits, 192 image variants, 64 packets, 286720 action checks')
    print('Random 1/64, constant with support 1/40 or 1/16, engineered 64/64, memory 40/40 and 0/16')
    print('Rejected 4 malformed wires, 2 hidden fields and 70 corrupted replays')
if __name__=='__main__':run()
