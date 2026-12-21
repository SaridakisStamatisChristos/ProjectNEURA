from audit import *
from itertools import combinations
pilot=range(15201,15206)
confirm=range(15301,15331)

def pairs(s,test):
    tr,te=split(s)
    ab=np.array(list(combinations(te,2))) if test else np.random.default_rng([s,41]).permutation(tr).reshape(20,2)
    return np.vstack([ab,ab[:,::-1]])

def vectors(ab):
    b=bank()[:,np.r_[0:27,54:63]]
    return b[ab].reshape(-1,72)

def training(s):
    n=50000 if s in pilot else 200000
    r=np.random.default_rng([s,42])
    t=r.integers(40,size=n)
    return t,r.permuted(np.column_stack([t,(t+20)%40]),axis=1)

def fit_sequence(s):
    ab=pairs(s,False)
    t,a=training(s)
    train.worker=worker
    train.stream=lambda seed,n:zip(t.reshape(-1,100),a.reshape(-1,100,2))
    data=train.train(s,'3',np.resize(vectors(ab),(64,72)),len(t))
    save(root/f'{s}-time.npz',data)

def controls():
    d={}
    for s in [*pilot,*confirm]:
        tr,te=split(s)
        ids=pairs(s,False)
        assert np.array_equal(np.sort(ids[:,0]),tr)
        assert np.array_equal(ids[:20],ids[20:,::-1])
        d[str(s)]=hashlib.sha256(np.r_[tr,te,ids.ravel()].astype('u1').tobytes()).hexdigest()
    record(Path('time-splits.json'),d)
    ab=pairs(15301,True)
    clips=np.zeros((len(ab),8,11,21),'u1')
    clips[:,:3]=render(ab[:,0],True,1,-1,1)
    clips[:,4:7]=render(ab[:,1],False,-1,1,1)
    assert not clips[:,[3,7]].any()
    x=np.hstack([pixels(clips[:,i:i+3])[:,np.r_[0:27,54:63]] for i in [0,4]])
    assert np.array_equal(x,vectors(ab)) and len(np.unique(x,axis=0))==1560
    assert np.array_equal(x[:780,:36],x[780:,36:])
    print('PASS 1560 orders, matched end frames and temporal features')

if __name__=='__main__':
    root.mkdir(exist_ok=True)
    controls()
    for s in map(int,sys.argv[1:]):
        assert s in pilot or s in confirm
        if not (root/f'{s}-time.npz').exists():fit_sequence(s)
