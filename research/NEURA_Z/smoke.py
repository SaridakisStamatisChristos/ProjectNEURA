from run import train
from score import *
from analysis import original
import platform

def smoke():
    print(platform.platform(),sys.version,np.__version__)
    controls()
    original()
    s=20201
    b=bank()
    t,tray,x,_=trials(s,split(s)[0],20,b)
    for arm in ARMS:
        d=train(s,arm,400)
        audit(d['log'],s,arm,400)
        bad=d['log'].copy()
        bad[-1,-1]^=1
        try:audit(bad,s,arm,400)
        except AssertionError:pass
        else:raise AssertionError('accepted false reward')
        m=np.zeros((len(t),3),'u1') if arm=='silent' else emit(matrices(d,'sender'),x)
        assert m.max()<(2 if arm=='binary' else 4)
        w=matrices(d,'receiver')
        y=listen(w,m,tray,b)
        assert np.array_equal(listen(w,m,tray[:,::-1],b),63-y)
        if arm=='3':
            again=train(s,arm,400)
            assert all(np.array_equal(again[k],v) for k,v in d.items())
            known=emit(matrices(d,'sender'),b[split(s)[0]])
            assert len(observers(split(s)[0],b,d['log'],known,m,tray))==4
    print('PASS five arms, deterministic replay, corruption, reversed trays and eleven original tests')
if __name__=='__main__':smoke()
