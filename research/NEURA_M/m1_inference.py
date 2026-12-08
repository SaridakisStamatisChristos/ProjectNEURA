"""Confirmatory inference on independent pair/seed units. No trainer imports."""
import collections,json,math,pathlib,random,sys

def exact_p(delta):
    counts={0:1}
    for v in delta:
        nxt=collections.Counter()
        for t,n in counts.items():
            nxt[t+v]+=n;nxt[t-v]+=n
        counts=dict(nxt)
    observed=abs(sum(delta))
    return sum(n for t,n in counts.items() if abs(t)>=observed)/2**len(delta)

def ci(delta):
    rng=random.Random(5401);n=len(delta)
    b=sorted(sum(rng.choice(delta) for _ in range(n))/(16*n) for _ in range(10000))
    def q(p):
        x=(len(b)-1)*p;i=int(x);return b[i]*(1-(x-i))+b[min(i+1,len(b)-1)]*(x-i)
    return [q(.025),q(.975)]

def main():
    out=pathlib.Path(sys.argv[1]);config=json.loads(pathlib.Path(sys.argv[2]).read_text())
    cases=json.loads((out/'cases.json').read_text());result={}
    for family in config['families']:
        selected=[c for c in cases if c['family']==family];delta=[];secondary=[]
        for c in selected:
            a=next(r for r in c['methods']['information_gain']['records'] if r['anchors']==4)
            b=next(r for r in c['methods']['random']['records'] if r['anchors']==4)
            delta.append(round(16*(a['metrics']['posterior_map']['exact_task']-b['metrics']['posterior_map']['exact_task'])))
            secondary.append(round(16*(a['metrics']['posterior_map']['exact_message']-b['metrics']['posterior_map']['exact_message'])))
        n=len(delta);r={'n':n,'seeds':[c['seed'] for c in selected],'paired_success_count_deltas':delta,'paired_message_count_deltas':secondary,'delta':sum(delta)/(16*n),'message_delta':sum(secondary)/(16*n)}
        if family in config['primary']['inference_families']:
            r.update({'bootstrap95':ci(delta),'p_exact_sign_flip':exact_p(delta),'inference':'independent pair seeds; paired sign-exchangeability null assumption'})
        else:
            r['inference']='descriptive historical pairs; no independent confirmation claim'
        result[family]=r
    fam=config['primary']['inference_families'];ordered=sorted(fam,key=lambda f:result[f]['p_exact_sign_flip']);running=0.
    for i,f in enumerate(ordered):
        r=result[f];running=max(running,min(1.,(len(ordered)-i)*r['p_exact_sign_flip']));r['p_holm']=running
        r['scientific_outcome']='SUPPORTED_BOUNDED' if r['delta']>=.05 and r['bootstrap95'][0]>0 and running<.05 else 'NOT_SUPPORTED'
    (out/'inference.json').write_text(json.dumps(result,indent=2)+'\n')
    print('M1_INFERENCE '+json.dumps(result,separators=(',',':')),flush=True)
if __name__=='__main__':main()
