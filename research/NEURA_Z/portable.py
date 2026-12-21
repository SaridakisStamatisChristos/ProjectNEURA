"""Lossless predicted-object replay on both platforms. Private archives also retain weights."""
from scenes import *
import hashlib

def design(s,label):
    salt=20 if label=='f' else 40
    support=split(s)[0 if label=='f' else 2]
    targets=rng(s,salt).permutation(np.repeat(support,64))
    tray=rng(s,salt+1).random((len(targets),64)).argsort(1)
    source=rng(s,salt+4).permutation(len(targets))
    return salt,support,targets,tray,source

def compress(s):
    out={}
    with np.load(ROOT/f'{s}-evaluation.npz') as tape:
        for label in ('f','v')[:1 if s in PILOT else 2]:
            salt,items,t,tray,order=design(s,label)
            assert np.array_equal(tape[label+'_target'],t)
            assert np.array_equal(tape[label+'_tray'],tray)
            ix=np.arange(len(t))
            for name in sorted(tape.files):
                if not name.startswith(label+'_y_'):continue
                k=name.replace('_y_','_')
                y=tape[name]
                selected=tray[ix,y]
                if k.endswith('_position'):
                    assert np.all(y==y[0])
                    out[k]=int(y[0])
                elif k.endswith('_random'):
                    assert np.array_equal(y,rng(s,salt+5).integers(64,size=len(t)))
                    out[k]=None
                else:
                    origin=t[order] if k.endswith('_shuffle') else t
                    table=np.array([selected[origin==item][0] for item in items],'u1')
                    residual=np.flatnonzero(selected!=table[items.searchsorted(origin)])
                    out[k]=[table.tobytes().hex(),[[int(i),int(selected[i])] for i in residual]]
                out.setdefault('hashes',{})[k]=hashlib.sha256(y.tobytes()).hexdigest()
    return out

def replay(s,encoded,row):
    scores={}
    for label in ('f','v')[:1 if s in PILOT else 2]:
        salt,items,t,tray,order=design(s,label)
        ix=np.arange(len(t))
        for k,v in encoded.items():
            if not k.startswith(label+'_'):continue
            if k.endswith('_position'):y=np.full(len(t),v,'u1')
            elif k.endswith('_random'):y=rng(s,salt+5).integers(64,size=len(t)).astype('u1')
            else:
                origin=t[order] if k.endswith('_shuffle') else t
                selected=np.frombuffer(bytes.fromhex(v[0]),dtype='u1')[items.searchsorted(origin)]
                for i,item in v[1]:selected[i]=item
                y=(tray==selected[:,None]).argmax(1).astype('u1')
            assert hashlib.sha256(y.tobytes()).hexdigest()==encoded['hashes'][k]
            scores[k]=float(np.mean(tray[ix,y]==t))
            assert scores[k]==row[k],(s,k)
    assert set(scores)=={k for k in row if k.startswith(('f_','v_'))}
    return 2560 if s in PILOT else 3584

if __name__=='__main__':
    if sys.argv[1:]==['--pack']:
        for start in range(20101,20131,5):
            values={str(s):compress(s) for s in range(start,start+5)}
            path=Path(f'trials-{start}.json')
            if not path.exists():path.write_text(json.dumps(values,separators=(',',':'))+'\n')
            assert values==json.loads(path.read_text())
    rows=json.loads(Path('results.json').read_text())
    count=0
    for start in range(20101,20131,5):
        values=json.loads(Path(f'trials-{start}.json').read_text())
        for s in range(start,start+5):
            count+=replay(s,values[str(s)],rows[s-20101])
    print('PASS every evaluated arm and control on',count,'target trials')
