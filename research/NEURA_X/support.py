"""Post hoc check for channels receiving no shallow training signal."""
from learn import *

def inspect(s,f):
    w=load(s,f)
    b=bank(f)
    trained=np.any(b[:12]!=0,axis=0)
    extra=np.any(b[12:]!=0,axis=0)&~trained
    for j,role in enumerate(['sender','receiver']):
        key=np.random.SeedSequence([s,91+j]).generate_state(4)
        init=Policy(role,key,'3').w['image']
        assert np.array_equal(init[extra],w[role+'_image'][extra])
    row={'trained_pixels':int(trained.sum()),'new_pixels':int(extra.sum())}
    masked=b.copy()
    masked[:,extra]=0
    assert np.array_equal(masked[:12],b[:12])
    with np.load(ROOT/f'{s}-{f}-eval.npz') as data:
        for d in (3,4):
            t=data[f'{d}_t'];a=data[f'{d}_a']
            m=send(w,masked[t],'3')
            act=receive(w,masked,m,a)
            row[str(d)]=float(np.mean(a[np.arange(len(t)),act]==t))
            row[f'{d}_masked_distinct']=len(np.unique(masked[GROUP[d]],axis=0))
            row[f'{d}_unchanged_packet']=float(np.mean((m==data[f'{d}_intact'][:,:3]).all(1)))
    return row

if __name__=='__main__':
    rows={str(s):{f:inspect(s,f) for f in FAMILIES} for s in TEST}
    record('support.json',rows)
    for f in FAMILIES:
        print(f,{k:np.mean([r[f][k] for r in rows.values()]).item() for k in rows['16101'][f]})
