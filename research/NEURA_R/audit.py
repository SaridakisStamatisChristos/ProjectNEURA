"""Cross-check encoder, independent wire parser, calibration and paired decisions."""
import sys,json
from pathlib import Path
import numpy as np
from verify import slots,check1,check2,check3,check4

def audit(root):
    if not __debug__:raise RuntimeError('Assertions required')
    scores=json.loads((root/'scores.json').read_text())
    assert sorted(map(int,scores))==[*range(10101,10106),*range(10111,10131)]
    effects=[]
    for seed,rows in scores.items():
        s=int(seed)
        with np.load(root/f'{seed}.npz',allow_pickle=False) as archive:
            r={k:archive[k] for k in archive.files}
        for dom,n,x in [('N',380,r['N_X']),('O',128,r['target'][:,:6])]:
            for j,P in enumerate(r[dom+'_projection']):
                view=x@P
                dist=np.sum((view[:,None,:]-r[dom+'_centers'][:,j])**2,axis=-1)
                assert np.array_equal(dist.argmin(1),r[dom+'_cat'][:,j])
                u=view@r[dom+'_axes'][:,j]
                u=(u-u[:n].mean())/max(1e-10,u[:n].std())
                assert np.allclose(u,r[dom+'_float'][:,j],atol=1e-10)
                assert np.array_equal(np.digitize(u,[-1.,0.,1.]),r[dom+'_latent'][:,j])
            rng=np.random.default_rng([s,63])
            draws=rng.random((len(x),8))
            for p,name in ((.04,'p04'),(.12,'p12')):
                e=(draws<p)@np.array([128,64,32,16,8,4,2,1])
                if name=='p04':assert np.array_equal(e,r[dom+'_noise'])
                if dom=='O':assert np.array_equal(e,r['noise_'+name])
        d=slots(r['b4_hybrid_wire'],4)
        w=r['b4_hybrid_w']
        pred=np.clip(w[0,6]+w[1+d[:,0],6]+w[5+d[:,1],6]+(d[:,2:]-1.5)@w[9:,6],0,1)
        bins=[[] for _ in range(10)]
        for p,t in zip(pred[256:384],r['target'][256:384,6]):bins[min(9,int(p*10))].append(p-t)
        assert abs(sum(abs(sum(b)) for b in bins)/128-rows[0]['b4_hybrid']['ece'])<1e-10
        if s==10101:
            for fn,k in [(check1,'b4_hybrid_wire'),(check2,'alloc1_wire'),(check3,'recv_repeat_clean'),(check4,'Nlatent_noisy')]:
                r[k][0]^=1
                try:fn(r)
                except AssertionError:pass
                else:raise AssertionError('mutated trace accepted')
                r[k][0]^=1
        if s>=10111:
            a,b,c,d=rows
            effects.append([1-a['b4_hybrid']['mse']/min(a['b4_cat']['mse'],a['b4_latent']['mse']),
                1-b['joint']/a['b4_hybrid']['mse'],1-c['learned']['p12']/c['hamming']['p12'],
                d['Nhybrid_0_380_0']['shape']-max(d['Ncat_0_380_0']['shape'],d['Nlatent_0_380_0']['shape'])])
    tests=json.loads((root/'tests.json').read_text())
    rng=np.random.default_rng(10190)
    assert len(tests)==4 and len(effects)==20
    for v,t in zip(np.array(effects).T,tests):
        coefficients=[1]
        for x in v:
            if x:coefficients=[a+b for a,b in zip(coefficients+[0],[0]+coefficients)]
        assert t['p']==sum(coefficients[sum(v>0):])/sum(coefficients)
        assert abs(t['mean']-sum(v)/20)<1e-12
        assert np.allclose(t['ci'],np.quantile(v[rng.integers(20,size=(10000,20))].mean(1),[.025,.975]))
    order=sorted(tests,key=lambda x:x['p'])
    for j,t in enumerate(order):
        h=min(1,max((4-i)*v['p'] for i,v in enumerate(order[:j+1])))
        assert h==t['holm'] and t['supported']==(h<=.05 and t['mean']>=.05 and t['ci'][0]>0)
    print('PASS: encoder, corruption, calibrated score and inference audit')
if __name__=='__main__':audit(Path(sys.argv[1]))
