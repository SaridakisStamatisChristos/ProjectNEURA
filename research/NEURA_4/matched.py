from pilot import *
from measure import evaluate
from audit import check
import hashlib,json
from concurrent.futures import ProcessPoolExecutor

PAIRS=range(40201,40231)
BASE=Path('matched')
ARMS=('partial','exact')

def run(s):
    logs=[]
    for arm in ARMS:
        root=BASE/arm
        root.mkdir(exist_ok=True,parents=True)
        d=train(s,exact=arm=='exact')
        save(root/f'{s}.npz',d)
        logs.append(d['log'])
    a,b=logs
    assert np.array_equal(a[:,:4],b[:,:4]) and np.array_equal(a[:32],b[:32])
    return s

def record(p,data):
    if not p.exists():p.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert json.loads(p.read_text())==data

def lock():
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for s in PAIRS for arm in ARMS
            for p in [BASE/arm/f'{s}.npz']}

def assess(s):
    pair={}
    for arm in ARMS:
        root=BASE/arm
        row=evaluate(s,root,exact=arm=='exact')
        row['audit_counts']=check(row,root)
        with np.load(root/f'{s}.npz') as ar:
            hits=ar['log'][:,-1]
        row['perfect']=int(sum((hits==4).astype(int)))
        row['positive']=row['perfect'] if arm=='exact' else int(np.count_nonzero(hits))
        pair[arm]=row
    return pair

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        if sys.argv[1]=='train':
            for s in pool.map(run,PAIRS):print(s,flush=True)
            record(Path('locked.json'),lock())
        elif sys.argv[1]=='score':
            assert json.loads(Path('locked.json').read_text())==lock()
            record(Path('paired.json'),list(pool.map(assess,PAIRS)))
        else:raise ValueError
