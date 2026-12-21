"""Fresh-process checks on frozen predictions and inference."""
from audit import *
from stats import summarize
from sequence import confirm,pairs
import math

def checks():
    rows=json.loads(Path('rows.json').read_text())
    summary=summarize(rows)
    assert summary==json.loads(Path('summary.json').read_text())
    for i,k in enumerate(['W2','W3']):
        vals=[]
        for s in CONFIRM:
            row=rows[str(s)]
            v=min(row['accuracy']-.5,row['accuracy']-row['bag']) if i==0 else min(row['edit']-row['random'],row['edit']-row['back'])
            assert abs(v-row[k])<1e-14
            vals.append(v)
        dist=np.array([1.])
        for v in vals:
            if v:dist=np.convolve(dist,[.5,.5])
        test=summary['tests'][k]
        assert test['p']==float(dist[sum(x>0 for x in vals):].sum())
        ix=np.random.default_rng(15902+i).integers(30,size=(10000,30))
        counts=np.take(np.rint(np.array(vals)*2560),ix).sum(1)
        limits=np.interp([249.975,9749.025],np.arange(10000),np.sort(counts))/76800
        np.testing.assert_allclose(limits,test['ci'],atol=1e-13,rtol=0)
        allp=[z['p'] for z in summary['tests'].values()]+[1.]*6
        adj=max(p*sum(q>=p for q in allp) for p in allp if p<=test['p'])
        assert min(1.,adj)==test['holm']
    print('PASS integer counts, sign distribution, intervals and Holm family')

def replay():
    rows=json.loads(Path('rows.json').read_text())
    for s in CONFIRM:
        w=load(s,'ordered')
        with np.load(root/f'{s}-eval.npz') as data:
            # Reorder candidate pairs and substitute dummy external identifiers.
            a=data['a2'][:,::-1]
            m=data['m2']
            p=receive(w,bank(),m,a)
            assert np.array_equal(a[np.arange(len(a)),p],data['a2'][np.arange(len(a)),data['p2']])
            assert np.mean(a[np.arange(len(a)),p]==data['u'])==rows[str(s)]['pair']
            # Exhaust all new shifts for both camera directions.
            for f,x,y in product([0,1],range(-1,2),range(-1,2)):
                assert np.array_equal(pixels(render(split(s)[1],f,x,y,1)),bank()[split(s)[1]])
    print('PASS replay of blind role decisions and all shifted appearances')

def sequence_check():
    rows=json.loads(Path('time-confirm.json').read_text())
    for s in confirm:
        with np.load(root/f'{s}-seq-1.npz') as d:
            ab=pairs(s,True)
            assert np.array_equal(ab[d['a'][:,0]],ab[d['a'][:,1]][:,::-1])
            assert np.array_equal(np.sort(d['t']),np.repeat(np.arange(1560),2))
            for k,v in rows[str(s)].items():
                assert float(np.mean((d['a']==d['t'][:,None]).argmax(1)==d[k]))==v
    print('PASS 30 temporal panels and 93600 choices')

if __name__=='__main__':
    checks()
    if '--raw' in sys.argv:replay()
    if '--time' in sys.argv:sequence_check()
