"""Small end-to-end worker check without opening confirmation data."""
from sequence import *
from lock import fit,edit

if __name__=='__main__':
    s=15999
    ids=split(s)[0]
    t,a=trials(s,ids,200,'mixed',2)
    ix=np.full(80,-1)
    ix[ids]=np.arange(40)
    train.worker=worker
    train.stream=lambda seed,n:zip(ix[t].reshape(-1,100),ix[a].reshape(-1,100,4))
    for arm in ['3','flat']:
        out=train.train(s,arm,bank()[np.resize(ids,64)],200)
        validate_log(out['log'],ix[t],ix[a],3)
    m=np.array(list(product(range(4),repeat=3)))
    target=(3-m[:,::-1])
    rule,hits=fit(m,target)
    assert hits==64 and np.array_equal(edit(m,rule),target)
    print('PASS ordered and sorted workers plus exact reversal fixture')
