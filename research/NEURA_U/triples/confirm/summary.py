from batch import *
import math

def verify(s):
    row=json.loads((root/f'{s}-row.json').read_text())
    for phase in ('v','f','all'):
        full=phase=='all'
        with np.load(root/f"{s}-{'full' if full else 'eval'}.npz") as ar:
            t=ar['target' if full else phase+'_t']
            a=ar['tray' if full else phase+'_a']
            ids=world3.split(s)[0 if phase=='f' else 1]
            assert np.array_equal(t,np.tile(ids,64))
            assert np.all(np.diff(np.sort(a,axis=1),axis=1)>0)
            assert np.all((a==t[:,None]).sum(1)==1)
            truth=(a==t[:,None]).argmax(1)
            for k in ('3','whole'):
                prefix=phase+'_'+k+'_'
                m=ar[prefix+'base'][:,:3]
                for name in ('base','shuffle','constant'):
                    key=prefix+name
                    z=ar[key]
                    if name=='shuffle':assert sorted(map(bytes,z[:,:3]))==sorted(map(bytes,m))
                    if name=='constant':assert not z[:,:3].any()
                    assert row[key]==np.mean(truth==z[:,3])
            coords=np.indices((4,4,4)).reshape(3,-1)
            for i,div in enumerate([16,4,1]):
                pair=np.delete(coords,i,axis=0)
                hit=(pair[:,a]==pair[:,t,None]).all(0)&np.isin(a,ids)
                count=hit.sum(1)
                if full:assert np.all(count==2)
                else:assert row[phase+'_pair_'+str(div)]==np.mean(1/count)
    return row

def analyze(rows):
    assert set(rows)==set(map(str,seeds))
    means={k:math.fsum(r[k] for r in rows.values())/30 for k in rows['14551']}
    tests={}
    for i,k in enumerate(['v_whole_base','v_3_shuffle']):
        x=np.array([rows[str(s)]['v_3_base']-rows[str(s)][k] for s in seeds])
        wins=int(sum(x>0))
        n=int(sum(x!=0))
        p=sum(math.comb(n,j) for j in range(wins,n+1))/2**n
        boot=np.random.default_rng(14591+i).choice(x,(10000,30)).mean(1)
        ci=np.percentile(boot,[2.5,97.5]).tolist()
        assert abs(x.mean()-means['v_3_base']+means[k])<1e-12
        dist=np.array([1.])
        for j in range(n):dist=np.convolve(dist,[.5,.5])
        assert dist[wins:].sum()==p
        samples=np.random.default_rng(14591+i).integers(30,size=(10000,30))
        limits=np.interp([249.975,9749.025],np.arange(10000),np.sort((x*2048)[samples].sum(1)))/61440
        np.testing.assert_allclose(limits,ci,rtol=0,atol=1e-14)
        tests[k]=dict(gain=float(x.mean()),ci=ci,wins=wins,ties=30-n,p=p)
    for v in tests.values():
        v['holm']=min(1.,max(2*min(w['p'] for w in tests.values()),v['p']))
        v['passed']=v['holm']<=.05 and v['gain']>=.1 and v['ci'][0]>0
    return dict(means=means,tests=tests)

if __name__=='__main__':
    p=root/'rows.json'
    if '--verify' in sys.argv:
        rows={str(s):verify(s) for s in seeds}
        if not p.exists():p.write_text(json.dumps(rows,indent=2,sort_keys=True)+'\n')
        assert json.loads(p.read_text())==rows
    result=analyze(json.loads(p.read_text()))
    print(result)
    q=root/'summary.json'
    if not q.exists():q.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    assert result==json.loads(q.read_text())
