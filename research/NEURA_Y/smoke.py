from evaluate import audit
from train import train
from population import play
from culture_score import verify
import numpy as np

def reject(f,*args):
    try:f(*args)
    except AssertionError:return
    raise AssertionError('corruption accepted')

if __name__=='__main__':
    for arm in ['one','talk','replay','dummy']:
        d=train(17990,arm,300)
        audit(d['log'],17990,300,arm)
        if arm=='talk':
            again=train(17990,arm,300)
            assert all(np.array_equal(again[k],v) for k,v in d.items())
        d['log'][0,4]^=1
        reject(audit,d['log'],17990,300,arm)
    for arm in ('stable','reset','shuffle','grow'):
        d=play(17991,arm,4000)
        verify(d,17991,arm,4000)
        d['log'][0,0]^=1
        reject(verify,d,17991,arm,4000)
    print('PASS isolated workers, replay, turnover and corruption tests')
