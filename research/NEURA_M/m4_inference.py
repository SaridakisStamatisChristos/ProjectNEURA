"""Frozen seed-paired noise-awareness inference, with Holm correction."""
import itertools,json,pathlib,sys
import numpy as np
def main():
    conf=pathlib.Path(sys.argv[1]);cfg=json.loads(conf.read_text());out=pathlib.Path(sys.argv[2]);cases=json.loads((out/'cases.json').read_text())
    keys={(c['budget'],c['architecture'],c['train_channel'],c['seed']):c for c in cases}
    assert len(keys)==len(cases) and set(keys)==set(itertools.product(cfg['budgets'],cfg['architectures'],cfg['train_channels'],cfg['seeds']))
    rng=np.random.default_rng(cfg['analysis']['bootstrap_seed']);res={};curves={}
    for arch in cfg['architectures']:
        d=[]
        for seed in cfg['seeds']:
            ds=[]
            for b in cfg['budgets']:
                for noise in ['bsc','erasure']:
                    ds.append(keys[b,arch,'clean',seed]['metrics'][noise]['test']['attribute_distortion']-keys[b,arch,noise,seed]['metrics'][noise]['test']['attribute_distortion'])
            d.append(float(np.mean(ds)))
        v=np.array(d);boot=v[rng.integers(len(v),size=(cfg['analysis']['bootstrap_draws'],len(v)))].mean(1);sums=np.array([0.])
        for item in v:sums=np.concatenate((sums+item,sums-item))
        res[arch]={'paired_seed_differences':d,'n':len(v),'effect':float(v.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'p_exact_signflip':float(np.mean(np.abs(sums)>=abs(v.sum())-1e-12))}
        curves[arch]={}
        for b in cfg['budgets']:
            curves[arch][str(b)]={}
            for tr,ev in itertools.product(cfg['train_channels'],cfg['eval_channels']):
                rows=[keys[b,arch,tr,s]['metrics'][ev]['test'] for s in cfg['seeds']]
                curves[arch][str(b)][tr+'/'+ev]={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    prior=0.
    for i,arch in enumerate(sorted(res,key=lambda k:res[k]['p_exact_signflip'])):
        r=res[arch];prior=max(prior,min(1.,(len(res)-i)*r['p_exact_signflip']));r['p_holm']=prior;r['supported']=bool(r['effect']>=.05 and r['ci95'][0]>0 and prior<.05)
    result={'primary_supported_any':any(v['supported'] for v in res.values()),'result':res,'rate_distortion':curves,'method':'paired seed mean across five budgets and both noisy channels; exact sign-flip under exchangeability, Holm two architectures, bootstrap CI; descriptive curves'}
    (out/'inference.json').write_text(json.dumps(result,indent=2)+'\n');print('M4_INFERENCE '+json.dumps(result,separators=(',',':')),flush=True)
if __name__=='__main__':main()
