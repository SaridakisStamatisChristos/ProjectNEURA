"""Post hoc shuffled-message diagnostic, no training or selection."""
from run import *
from verify import receive
bank=train.check()
rows={}
for k in arms:
    scores=[]
    for s in range(14301,14306):
        p=Path(f'v4/data/{s}-{k}.npz')
        with np.load(p) as ar:w=dict(ar)
        with np.load(p.with_name(p.stem+'-eval.npz')) as d:
            t=d['v_target']
            a=d['v_tray']
            m=d['v_base'][:,:3]
            assert np.array_equal(a,trays(t,np.random.default_rng([s,904])))
            assert np.array_equal(receive(w,bank,m,a),d['v_base'][:,3])
            shuffled=np.random.default_rng([s,909]).permutation(m)
            pred=receive(w,bank,shuffled,a)
            scores.append(float(np.mean(a[np.arange(len(t)),pred]==t)))
    rows[k]=scores
    print(k,np.mean(scores))
p=Path('v4/shuffle.json')
if not p.exists():p.write_text(json.dumps(rows,indent=2)+'\n')
assert json.loads(p.read_text())==rows
