from train import train,check,np

if __name__=='__main__':
    data=train(14101,'3',check(),200000)
    with np.load('series/data/14101-3.npz') as ar:
        assert set(ar.files)==set(data)
        for k,v in data.items():assert np.array_equal(ar[k],v),k
    print('Exact replay of 14101 primary actions, rewards, messages and weights')
