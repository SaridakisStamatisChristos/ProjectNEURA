from world import record,np,json,Path
import math

def read(name):return json.loads(Path(name+'.json').read_text())
def mean(rows,k):return float(np.mean([r[k] for r in rows]))

def compute():
    tests={k:{'p':v['p']} for k,v in read('../NEURA_X/summary')['tests'].items()}
    d,c=read('dialogue'),read('culture')
    assert [r['seed'] for r in d]==list(range(17101,17131))
    assert [r['seed'] for r in c]==list(range(17301,17331))
    for j in range(2,5):
        key='Y'+str(j)
        rows=c if j==4 else d
        vals=np.array([r[key] for r in rows])
        if j==2:alt=[r['talk_hidden']-.8125 for r in d]
        if j==3:alt=[r['hidden_loss_count']/3072-r['clear_loss_count']/3072 for r in d]
        if j==4:alt=[min(r['stable']-r[k] for k in ('shuffle','reset')) for r in c]
        assert np.allclose(vals,alt,rtol=0,atol=1e-12)
        wins=int(sum(vals>0))
        n=int(np.count_nonzero(vals))
        p=sum(math.comb(n,i) for i in range(wins,n+1))/2**n
        dist=[1.]
        for _ in range(n):dist=np.convolve(dist,[.5,.5])
        assert sum(dist[wins:])==p
        samples=np.random.default_rng(17900+j).choice(vals,(10000,30)).mean(1)
        ci=np.percentile(samples,[2.5,97.5])
        ix=np.random.default_rng(17900+j).integers(30,size=(10000,30))
        check=np.sort(np.array(alt)[ix].sum(1)/30)
        assert np.allclose(ci,np.interp([249.975,9749.025],np.arange(10000),check),rtol=0,atol=1e-12)
        tests[key]=dict(p=p,gain=float(vals.mean()),ci=ci.tolist(),wins=wins,ties=30-n)
    assert len(tests)==11
    ps=[r['p'] for r in tests.values()]
    adj=0
    for i,k in enumerate(sorted(tests,key=lambda k:tests[k]['p'])):
        r=tests[k]
        adj=min(1,max(adj,(11-i)*r['p']))
        assert adj==min(1,max(p*sum(q>=p for q in ps) for p in ps if p<=r['p']))
        r['holm']=adj
        if k.startswith('Y'):r['passed']=adj<=.05 and r['gain']>=.1 and r['ci'][0]>0
    stages=[]
    for j in range(3):
        group=[r['growth']['stages'][j] for r in c]
        times=[r['acquired'] for r in group if r['acquired'] is not None]
        row={k:mean(group,k) for k in group[0] if k not in ('code','acquired')}
        row.update(censored=30-len(times),median_if_acquired=float(np.median(times)) if times else None)
        stages.append(row)
    return dict(tests=tests,dialogue={k:mean(d,k) for k in d[0] if k!='seed'},
                turnover={k:mean(c,k) for k in c[0] if k not in ('growth','seed') and not k.endswith('_stages')},growth=stages)
if __name__=='__main__':
    data=compute()
    record('summary.json',data)
    print(json.dumps(data))
