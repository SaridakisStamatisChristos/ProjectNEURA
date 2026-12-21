"""Reconstruct choices, semantic edits and shortcut accuracy from saved traces."""
from scenes import *
from collections import Counter

def shortcuts(d):
    words=[WORDS[i] for i in GROUP[d]]
    local=[w[:3] for w in words]
    flat=[(w[0],sum(w[1:])) for w in words]
    def expected(keys):
        counts=Counter(keys)
        return sum(1/counts[k] for k in keys)/len(keys)
    assert np.isclose(expected(local),8/len(words))
    assert np.isclose(expected(flat),2*(d+1)/len(words))
    return dict(local=8/len(words),flat=2*(d+1)/len(words))

def verify(s,f):
    name=f'{s}-{f}'
    mask=json.load(open('locks.json'))[name]['mask']
    row=json.loads((ROOT/f'{name}.json').read_text())
    with np.load(ROOT/f'{name}-eval.npz') as ar:z=dict(ar)
    for d in range(1,5):
        ids=GROUP[d]
        data=row[str(d)]
        def col(key):return z[f'{d}_{key}']
        t,a=col('t'),col('a')
        assert np.array_equal(t,np.tile(ids,64)) and np.all(np.sort(a,axis=1)==ids)
        truth=np.argmax(a==t[:,None],axis=1)
        for key in ('intact','shuffle','constant'):
            assert np.mean(col(key)[:,-1]==truth)==data[key]
        m=col('intact')[:,:3]
        assert np.array_equal(np.tile(m[:len(ids)],(64,1)),m)
        codes=m@[16,4,1]
        assert np.array_equal(np.sort(codes),np.sort(col('shuffle')[:,:3]@[16,4,1]))
        assert not col('constant')[:,:3].any()
        if d==2:
            p=z['pair']
            for u,v,w in p[:,:3]:
                assert u in (v,w) and WORDS[v]==(WORDS[w][0],WORDS[w][2],WORDS[w][1]) and w!=v
            assert np.mean(p[:,0]==p[np.arange(len(p)),1+p[:,-1]])==data['attachment']
        if d<3:continue
        def edit(k):return col('edit_'+k)
        cases=edit('cases')
        a=edit('tray')
        assert np.all(np.sort(a,axis=1)==ids)
        # Within a depth binary path indices start with the two subtree bits.
        scale=2**(d-1)
        src,don,goal=(cases-ids[0]).T
        assert np.all(src//scale!=don//scale) and np.all(src%scale!=don%scale)
        assert np.array_equal(goal,(don//scale)*scale+src%scale)
        assert len(set(map(tuple,cases)))==len(cases)==len(ids)*3*(scale-1)
        assert np.array_equal(edit('original')[:,:3],m[src])
        assert np.array_equal(edit('donor')[:,:3],m[don])
        mixed=np.column_stack([m[don if j in mask else src,j] for j in range(3)])
        assert np.array_equal(edit('copy')[:,:3],mixed)
        h=(mixed!=m[src]).sum(1)
        assert np.array_equal(h,(edit('random')[:,:3]!=m[src]).sum(1))
        assert np.mean(h>0)==data['changed']
        pos=np.argsort(a,axis=1)
        def right(key,v):return edit(key)[:,-1]==pos[np.arange(len(v)),v]
        ok=right('original',src)
        for key,metric in [('copy','joint'),('random','random'),('donor','donor')]:
            changed=(edit(key)[:,:3]!=m[src]).any(1)
            assert np.mean(ok&changed&right(key,goal))==data[metric]
        pred=a[np.arange(len(a)),edit('copy')[:,-1]]-ids[0]
        assert np.mean(pred%scale==src%scale)==data['preserved']
        assert np.mean(pred//scale==don//scale)==data['replaced']
        counts=np.bincount(codes[:len(ids)],minlength=64)[mixed@[16,4,1]]
        assert np.mean(counts==0)==data['absent'] and np.mean(counts>1)==data['ambiguous']
    return row

if __name__=='__main__':
    rows={str(s):{f:verify(s,f) for f in FAMILIES} for s in TEST}
    p=Path('rows.json')
    if not p.exists():p.write_text(json.dumps(rows,sort_keys=True,indent=1)+'\n')
    assert json.loads(p.read_text())==rows
    print('PASS 60 models, action traces, attachments, complete donor coverage and semantic counts')
