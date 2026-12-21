"""One synthetic batch with 40 choices and a 64-row bank, including spawn."""
from run import train, np, trays, worker

def fixture(s,n):
    t=np.arange(100,dtype='u1')%40
    yield t,trays(t,np.random.default_rng(s))

if __name__=='__main__':
    assert train.worker is worker and worker.__module__=='v4.agents'
    train.stream=fixture
    bank=np.random.default_rng(998).normal(size=(64,72)).astype('f')
    log=train.train(998,'3',bank,100)['log']
    t,a=next(fixture(998,100))
    assert np.all(log[:,-2]<40)
    assert np.array_equal(log[:,-1],a[np.arange(100),log[:,-2]]==t)
    print('PASS 40-way masked worker')
