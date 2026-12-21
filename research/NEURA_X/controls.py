from scenes import *

def parse(im,f):
    # Independent geometric solver uses bounding boxes of visible ink.
    (y,x),=np.argwhere(im==64)
    for k in range(4):
        rot=np.rot90(im,k)
        (y,x),=np.argwhere(rot==64)
        if y<=4 and x<=4:break
    ink=np.isin(rot,[100,200])
    ys,xs=np.where(ink)
    def color(value):
        if value not in (100,200):raise ValueError('bad color')
        return int(value==200)
    if f=='boxes':
        row=rot[(ys.max()+ys.min())//2,xs.min():xs.max()+1]
        if len(row)%2!=1 or not np.array_equal(row,row[::-1]):raise ValueError('asymmetric box')
        return tuple(map(color,row[len(row)//2:]))
    start=xs.min()
    mid=(ys.max()+ys.min())//2
    path=[color(rot[mid,start])]
    for j in range(start+1,xs.max()+1,2):
        if rot[mid,j+1]!=40:raise ValueError('missing successor')
        path.append(color(rot[mid,j]))
    return tuple(path)

def solve(src,dst,f):
    (j,),=np.argwhere(src[:,1].any((1,2)))
    target=parse(src[j,0],f)
    matches=[i for i,v in enumerate(dst) if parse(v[0],f)==target]
    if len(matches)!=1:raise ValueError('ambiguous or missing')
    return matches[0]

def stack_message(im,f):
    # Privileged control. Read outside in and pop the stack.
    stack=list(reversed(parse(im,f)))
    z=1
    while stack:z=2*z+stack.pop()
    return z//16,(z//4)%4,z%4

def check():
    seal()
    r=np.random.default_rng(16666)
    for f in FAMILIES:
        b=bank(f)
        assert len(np.unique(b,axis=0))==60
        for rot,x,y in product(range(4),range(-2,3),range(-2,3)):
            z=render(range(60),f,rot,x,y)
            assert np.array_equal(pixels(z),b)
            assert [parse(i,f) for i in z]==WORDS
        for ids in GROUP.values():
            for t in ids:
                src,_=scene(ids,f,r,t)
                dst,idx=scene(ids,f,r,novel=True)
                j=solve(src,dst,f)
                assert ids[idx[j]]==t
                assert np.array_equal(sensor(src,True),sensor(dst)[j])
                msg=stack_message(src[np.flatnonzero(src[:,1].any((1,2)))[0],0],f)
                assert max(msg)<4
                assert [l for l,v in enumerate(dst) if stack_message(v[0],f)==msg]==[j]
                for bad in [np.concatenate([dst,dst[j:j+1]]),np.delete(dst,j,axis=0)]:
                    try:solve(src,bad,f)
                    except ValueError:pass
                    else:raise AssertionError('invalid match accepted')
    for s in [*PILOT,*TEST]:
        for t,a in draws(s,2000):
            assert (a<12).all() and (np.diff(np.sort(a,axis=1),axis=1)>0).all()
            assert np.all((a==t[:,None]).sum(1)==1)
    print('PASS 12000 renders, 120 cross-layout targets and stack matches, 240 invalid scenes rejected')
if __name__=='__main__':check()
