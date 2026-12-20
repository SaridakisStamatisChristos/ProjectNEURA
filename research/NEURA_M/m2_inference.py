"""Predeclared seed-paired inference; no episode-level pseudo-replication."""
import collections, json, pathlib, sys
import numpy as np

def exact_sign_flip(d):
    counts={0:1}
    for v in d:
        nxt=collections.Counter()
        for k,n in counts.items():
            nxt[k+v]+=n;nxt[k-v]+=n
        counts=nxt
    return sum(n for k,n in counts.items() if abs(k)>=abs(sum(d)))/(2**len(d))

def main():
    cfg=json.loads(pathlib.Path(sys.argv[1]).read_text())
    out=pathlib.Path(sys.argv[2]);cases=json.loads((out/'cases.json').read_text())
    expected={(g,a,s) for g in cfg['splits'] for a in cfg['arms'] for s in cfg['seeds']}
    keys={(c['geometry'],c['arm'],c['seed']) for c in cases}
    assert len(cases)==len(expected) and keys==expected
    rng=np.random.default_rng(cfg['inference']['bootstrap_seed']);result={}
    for g in cfg['splits']:
        by={(c['arm'],c['seed']):c['metrics']['normal']['test'] for c in cases if c['geometry']==g}
        def paired(a,b):
            d=[]
            for s in cfg['seeds']:
                x,y=by[a,s],by[b,s]
                assert x['episodes']==y['episodes']==48
                d.append(round(48*x['accuracy'])-round(48*y['accuracy']))
            z=np.asarray(d)/48
            boot=z[rng.integers(len(z),size=(cfg['inference']['bootstrap_draws'],len(z)))].mean(axis=1)
            return {'integer_differences':d,'n':len(d),'effect':float(z.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'p_exact':exact_sign_flip(d)}
        result[g]={'primary':paired('learned_questions','one_way32'),'direction_matched_secondary':paired('learned_questions','direction_dummy4')}
    ordered=sorted(result,key=lambda g:result[g]['primary']['p_exact']);prev=0
    for i,g in enumerate(ordered):
        r=result[g]['primary'];prev=max(prev,min(1,(len(ordered)-i)*r['p_exact']));r['p_holm']=prev
        r['supported']=bool(r['effect']>=.05 and r['ci95'][0]>0 and prev<.05)
    record={'method':'exact two-sided sign-flip under paired sign-exchangeability; Holm two geometries; percentile paired bootstrap; secondary unadjusted descriptive','result':result,'primary_supported_any':any(v['primary']['supported'] for v in result.values())}
    (out/'inference.json').write_text(json.dumps(record,indent=2)+'\n')
    print('M2_INFERENCE '+json.dumps(record,separators=(',',':')),flush=True)
if __name__=='__main__':main()
