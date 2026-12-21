from events import *

def decode(z):
    # Independent observer uses brightness and connected glyph columns.
    def glyph(frame):
        y,x=np.where((frame>160)&(frame<255))
        mask=(frame[y.min():y.min()+3,x.min():x.min()+3]>160)
        i,=np.flatnonzero((GLYPHS==mask).all((1,2)))
        return i,y.min()
    a,top=glyph(z[0])
    b,_=glyph(z[2])
    y,x=np.where(z[1]==255)
    return INDEX[a,b,([2,4,6,8].index(y.item()-top+4))]

def controls():
    seal()
    B=bank()
    assert B.shape==(80,72) and len(np.unique(B,axis=0))==80
    ids=np.arange(80)
    for f,x,y,skin in product([0,1],range(-1,2),range(-1,2),range(2)):
        z=render(ids,f,x,y,skin)
        assert np.array_equal(pixels(z),B)
        assert np.array_equal(pixels(z[:,::-1]),B[REV])
        assert np.array_equal([decode(c) for c in z],ids)
    for s in [*PILOT,*CONFIRM]:
        parts=split(s)
        assert sorted(np.concatenate(parts))==list(range(80))
        for group in parts:
            assert len(group)==40 and set(REV[group])==set(group)
            for x,n in zip(E[group].T,[8,8,10]):assert np.all(np.bincount(x)==n)
            for j in [0,1]:
                assert np.all(np.bincount(4*E[group,j]+E[group,2])==2)
            tab=table(group)
            for kind in ('mixed','square'):
                t,a=trials(s,group,2560,kind,11)
                assert np.isin(a,group).all() and (np.diff(np.sort(a,axis=1),axis=1)>0).all()
                assert np.all((a==t[:,None]).sum(1)==1)
                assert np.all((a==REV[t,None]).sum(1)==1)
                if kind=='square':
                    # Any slot of a fixed unordered tray is right in one of four cases.
                    for row in tab[group,:4]:
                        assert all(set(tab[j,:4])==set(row) for j in row)
                # Engineered wire transmits directed modular difference and action.
                for i in group:
                    a0,b0,v=E[i]
                    code=lambda x:((x[1]-x[0])%5-1)*4+x[2]
                    assert sum(code(E[j])==code(E[i]) for j in tab[i])==1
    print('PASS 2880 clips including reversals, 35 balanced splits, four-way symmetry and engineered code')
if __name__=='__main__':controls()
