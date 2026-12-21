from train import check,ARMS,Policy
from edits import fit,key,apply
from stats import summarize,independently_check
from verify import send,receive
import numpy as np

def smoke():
    bank=check()
    tray=np.random.default_rng(4).permuted(np.tile(np.arange(64),(64,1)),axis=1)
    for arm in ARMS:
        a=Policy('sender',81,arm)
        b=Policy('receiver',88,arm)
        b.bank=bank
        weights={f'{name}_{k}':v for name,obj in [('sender',a),('receiver',b)] for k,v in obj.w.items()}
        msg=np.zeros((64,3),'u1') if arm=='silent' else a.emit(bank,False)
        if arm!='silent':assert np.array_equal(msg,send(weights,bank,arm))
        assert np.array_equal(b.select(tray,msg,False),receive(weights,bank,msg,tray))
    # Synthetic 4x4 code embedded in the grid, no learned records.
    tr=[8*x+y for x in range(4) for y in range(4) if x!=y]
    dev=[9*i for i in range(4)]
    packets={a:np.array([a//8,0,a%8]) for a in tr+dev}
    rules=fit(tr,dev,packets)
    assert rules['size']==1
    for a in tr:
        for b in dev:
            if key(a,b):assert np.array_equal(apply(packets[a],rules['table'][key(a,b)]),packets[b])
    rows=[dict(U3=.4,V1=-.5,V3=0,f_3=.5,f_silent=.1,f_shuffle=0,v_3=0,v_silent=0,
               v_shuffle=0,v_flat=0,v_near=0,v_frequency=0,edit=0,noise=0,other=0)]*30
    r=summarize(rows)
    independently_check(rows,r)
    assert [v['provisional'] for v in r['tests'].values()]==[True,False,False]
    print('PASS six frozen policies, synthetic edit recovery and sign tests')

if __name__=='__main__':smoke()

def pipeline():
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from train import stream,score
    from evaluate import evaluate,lock
    from verify import inspect
    import json
    # Synthetic actions, natively generated geometry, no learned checkpoints.
    import evaluate as ev,verify as vr
    from split import split
    ev.parts=vr.parts=lambda s:split(s)
    s=14201
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        bank=check()
        target,tray=map(np.concatenate,zip(*stream(s,200000)))
        for arm in ARMS:
            a=Policy('sender',118,arm)
            b=Policy('receiver',339,arm)
            weights={f'{name}_{k}':v for name,obj in [('sender',a),('receiver',b)] for k,v in obj.w.items()}
            width=int(arm) if arm.isnumeric() else 3
            log=np.zeros((len(target),width+3),'u1')
            log[:,0]=target
            log[:,-1]=tray[:,0]==target
            np.savez(root/f'{s}-{arm}.npz',log=log,**weights)
        (root/'edits.json').write_text(json.dumps({s:lock(s,root)}))
        evaluate(s,root)
        inspect(root,s,bank)
        print('PASS synthetic pipeline')

if __name__=='__main__':pipeline()
