"""Reproduce the two matched primary prefixes with the original pilot loop."""
from check import *
import run

if __name__=='__main__':
    s=14401
    bank=train.check()
    for k in ('hidden','exposed'):
        t,a=stream_for(s,k)
        tr=parts(s,k)[0]
        visible=bank.copy()
        if k=='hidden':visible[np.setdiff1d(np.arange(64),tr)]=bank[tr[0]]
        train.worker=run.worker
        train.stream=lambda seed,n:zip(t.reshape(-1,100),a.reshape(-1,100,40))
        saved=load(s,k)
        expected=weights(saved,50)
        expected['log']=saved['log'][:50000]
        actual=train.train(s,'3',visible,50000)
        assert set(expected)==set(actual)
        for key in actual:assert np.array_equal(expected[key],actual[key]),key
        print('PASS pilot prefix',k,flush=True)
