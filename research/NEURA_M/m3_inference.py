"""Frozen seed-paired curriculum inference, with two-domain Holm correction."""
import itertools,json,pathlib,sys
import numpy as np
def main():
    conf=pathlib.Path(sys.argv[1]);cfg=json.loads(conf.read_text());out=pathlib.Path(sys.argv[2]);cases=json.loads((out/'cases.json').read_text())
    expected=set(itertools.product(cfg['domains'],cfg['architecture'],cfg['schedule'],cfg['objective'],cfg['seeds']))
    keys={(c['domain'],c['architecture'],c['schedule'],c['objective'],c['seed']) for c in cases}
    assert len(cases)==len(expected) and keys==expected
    rng=np.random.default_rng(cfg['analysis']['bootstrap_seed']);res={}
    for domain in cfg['domains']:
        rows={(c['architecture'],c['schedule'],c['objective'],c['seed']):c for c in cases if c['domain']==domain}
        def score(c):return float(np.mean([m['normal']['exact'] for s,m in c['metrics'].items() if s!='train']))
        def contrast(axis,left,right):
            d=[]
            for seed in cfg['seeds']:
                a=[score(c) for k,c in rows.items() if k[3]==seed and k[axis]==left]
                b=[score(c) for k,c in rows.items() if k[3]==seed and k[axis]==right]
                d.append(float(np.mean(a)-np.mean(b)))
            v=np.array(d);boot=v[rng.integers(len(v),size=(cfg['analysis']['bootstrap_draws'],len(v)))].mean(1)
            sums=np.array([0.])
            for item in v:sums=np.concatenate((sums+item,sums-item))
            p=float(np.mean(np.abs(sums)>=abs(v.sum())-1e-12))
            return {'paired_seed_differences':d,'n':len(v),'effect':float(v.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'p_exact_signflip':p}
        res[domain]={'primary':contrast(1,'curriculum','uniform'),'invariance_secondary':contrast(0,'invariant','flattened'),'sparse_secondary':contrast(2,'sparse_exact','dense_bit')}
    prior=0.
    for i,domain in enumerate(sorted(res,key=lambda k:res[k]['primary']['p_exact_signflip'])):
        r=res[domain]['primary'];prior=max(prior,min(1.,(len(res)-i)*r['p_exact_signflip']));r['p_holm']=prior;r['supported']=bool(r['effect']>=.05 and r['ci95'][0]>0 and prior<.05)
    result={'primary_supported_any':any(v['primary']['supported'] for v in res.values()),'result':res,'method':'exact enumeration of paired signs, exchangeability assumption; Holm primary two domains; percentile paired bootstrap; secondary descriptive; fixed dataset'}
    (out/'inference.json').write_text(json.dumps(result,indent=2)+'\n');print('M3_INFERENCE '+json.dumps(result,separators=(',',':')),flush=True)
if __name__=='__main__':main()
