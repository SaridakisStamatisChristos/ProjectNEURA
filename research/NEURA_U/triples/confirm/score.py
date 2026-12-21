from batch import *
import measure
from verify import validate_log
measure.root=root
measure.seeds=seeds

def audit():
    seal()
    d={}
    for s in seeds:
        tr,test=world3.split(s)
        t,a=map(np.concatenate,zip(*learn.stream(s,200000)))
        assert np.array_equal(a.min(1),np.full(len(a),tr.min()))
        assert np.all(np.sort(a,axis=1)==tr) and set(t)==set(tr)
        for k in ('3','whole'):
            w=measure.archive(s,k)
            assert all(np.isfinite(v).all() for v in w.values())
            assert w['log'][:,-2].max()<32
            validate_log(w['log'],t,a,3)
            p=root/f'{s}-{k}.npz'
            d[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    assert len(d)==60
    record(root/'models.json',d)

def record(p,data):
    if not p.exists():p.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert json.loads(p.read_text())==data

def score(s,bank):
    digest=json.loads((root/'models.json').read_text())
    assert len(digest)==60
    for k in ('3','whole'):
        p=root/f'{s}-{k}.npz'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==digest[p.name]
    row=measure.evaluate(s,bank)
    test=world3.split(s)[1]
    t=np.tile(test,64)
    r=np.random.default_rng([s,904])
    a=r.permuted(np.tile(np.arange(64,dtype='u1'),(len(t),1)),axis=1)
    x=world3.features(world3.render(t,np.random.default_rng([s,905])))
    assert np.array_equal(x,bank[t])
    data={'target':t,'tray':a}
    for k in ('3','whole'):
        for name,q,act in measure.choices(measure.archive(s,k),k,bank,x,a,s):
            key=f'all_{k}_{name}'
            data[key]=np.column_stack([q,act]).astype('u1')
            row[key]=float(np.mean(a[np.arange(len(t)),act]==t))
    p=root/f'{s}-full.npz'
    if p.exists():
        with np.load(p) as ar:
            for k,v in data.items():assert np.array_equal(ar[k],v)
    else:np.savez_compressed(p,**data)
    record(root/f'{s}-row.json',row)
    print(s,'verified',flush=True)

if __name__=='__main__':
    if sys.argv[1:] == ['audit']:audit()
    else:
        bank=seal()
        for s in map(int,sys.argv[1:]):
            assert s in seeds
            score(s,bank)
