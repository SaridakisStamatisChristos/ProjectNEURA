"""Descriptive decomposition of choices already made, no further model calls."""
from scenes import *

def diagnostic(s,f):
    with np.load(ROOT/f'{s}-{f}-eval.npz') as data:
        metrics={}
        for d in [3,4]:
            def get(k):return data[str(d)+'_'+k]
            a,t,z=get('a'),get('t'),get('intact')
            chosen=a[np.arange(len(t)),z[:,-1]]
            source=np.array(WORDS[GROUP[d][0]:GROUP[d][-1]+1])
            truth=source[t-GROUP[d][0]]
            decoded=source[chosen-GROUP[d][0]]
            same=truth==decoded
            msg=z[:len(source),:3]
            # Flip a single relation with every other item held fixed.
            def sensitivity(position):
                changed=np.arange(len(source))^(1<<(d-position))
                assert np.all(source[changed,position]!=source[:,position])
                return float((msg!=msg[changed]).any(1).mean())
            metrics[str(d)]=dict(object=float(same[:,0].mean()),
                shallow_path=float(same[:,:3].all(1).mean()),
                outermost=float(same[:,-1].mean()),distinct=len(np.unique(msg,axis=0)),
                outer_signal=sensitivity(d),object_signal=sensitivity(0))
    return metrics

if __name__=='__main__':
    rows={str(s):{f:diagnostic(s,f) for f in FAMILIES} for s in TEST}
    p=Path('diagnostics.json')
    if not p.exists():p.write_text(json.dumps(rows,indent=1)+'\n')
    assert json.loads(p.read_text())==rows
    for f in FAMILIES:
        for d in ('3','4'):
            group=[r[f][d] for r in rows.values()]
            print(f,d,{k:round(np.mean([r[k] for r in group]).item(),5) for k in group[0]})
