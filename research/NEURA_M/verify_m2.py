"""M2 independent wire, split, frozen-policy and exact-gradient audit. No trainer imports."""
import gzip,hashlib,itertools,json,math,pathlib,sys
import numpy as np

MISSING=255
ADAPTIVE={'fixed_questions','random_questions','frozen_questions','learned_questions','exact_expectation'}
GRID=np.array(list(itertools.product(range(4),repeat=3)))

def req(ok,msg):
    if not ok:raise ValueError(msg)
def digest(b):return hashlib.sha256(b).hexdigest()

def validate_wire(e,arm,intervention):
    req(e.ndim==2 and e.shape[1]==13,'wire schema width')
    x,q,t,rt,a,ra,c,b,rb,y,reward,f,r=e.T
    req(np.all(x<64) and np.all(q<3) and np.all(y<4),'state/query/action bounds')
    req(np.array_equal(reward,(GRID[x,q]==y).astype(np.uint8)),'scalar reward mismatch')
    req(np.all(f+r<=5),'total budget')
    if arm in ADAPTIVE:
        req(np.all(t<=3) and np.all(rt<=3),'query range')
        expected=np.where(t==3,3,(t+1)%3) if intervention=='query_cyclic_corruption' else t
        req(np.array_equal(rt,expected),'query corruption')
        live=t!=3;go=c==1
        req(np.all(a[live]<2) and np.all(c[live]<2) and np.all(b[go]<2),'wire symbols')
        req(np.all(a[~live]==MISSING) and np.all(c[~live]==MISSING) and np.all(b[~go]==MISSING),'EOS/stop mask')
        if intervention=='constant_forward_answer':
            req(np.array_equal(ra,np.where(live,0,MISSING)) and np.array_equal(rb,np.where(go,0,MISSING)),'constant forward intervention')
        else:req(np.array_equal(a,ra) and np.array_equal(b,rb),'unexpected answer corruption')
        req(np.array_equal(f,live.astype(int)+go.astype(int)) and np.array_equal(r,2+live.astype(int)),'adaptive directional accounting')
        if arm=='fixed_questions':req(np.array_equal(t,q),'fixed query control')
    elif arm in ('one_way32','direction_dummy4'):
        limit=32 if arm=='one_way32' else 4
        req(np.all(a<limit) and np.all(ra<limit),'oneway range')
        req(np.all(f==(5 if limit==32 else 2)) and np.all(r==(0 if limit==32 else 3)),'oneway/dummy bit accounting')
        req(np.all(c==MISSING) and np.all(b==MISSING) and np.all(rb==MISSING),'oneway extra turn')
        req(np.all(t==(MISSING if limit==32 else 0)) and np.array_equal(t,rt),'dummy reverse content')
        req(np.array_equal(ra,np.zeros_like(a) if intervention=='constant_forward_answer' else a),'forward intervention')
    else:
        req(np.all(e[:,2:9]==MISSING) and np.all(f==0) and np.all(r==0),'no-channel violation')

def best(logits):return max(range(len(logits)),key=lambda i:logits[i])
def alpha_logits(weights,ctx,state):
    w=weights[ctx];a,b,c=map(int,GRID[state])
    return [w[12][i]+w[a][i]+w[4+b][i]+w[8+c][i] for i in range(len(w[0]))]
def beta_best(weights,ctx):return best(weights[ctx][0])

def frozen_replay(model,e,arm):
    A=model['alpha']['weights'];B=model['beta']['weights'];count=0
    for row in e.tolist():
        x,q,t,rt,a,ra,c,b,rb,y,reward,f,r=row
        if arm in ADAPTIVE:
            if arm not in ('random_questions','fixed_questions'):req(t==beta_best(B['question'],q),'frozen query policy')
            if t==3:tr=0
            else:
                req(a==best(alpha_logits(A['a1'],rt,x)),'frozen first answer')
                req(c==beta_best(B['cont'],6*q+2*t+ra),'frozen continuation')
                if c==0:tr=1+2*t+ra
                else:
                    req(b==best(alpha_logits(A['a2'],2*rt+a,x)),'frozen second answer')
                    tr=7+4*t+2*ra+rb
            req(y==beta_best(B['guess'],19*q+tr),'frozen receiver')
        elif arm in ('one_way32','direction_dummy4'):
            req(a==best(alpha_logits(A['send'],0,x)),'frozen sender')
            req(y==beta_best(B['guess'],(32 if arm=='one_way32' else 4)*q+ra),'frozen one-way receiver')
        else:req(y==beta_best(B['guess'],q),'no-channel receiver')
        count+=1
    return count

def probs(z):
    z=z-z.max(axis=1,keepdims=True);p=np.exp(z);return p/p.sum(axis=1,keepdims=True)
def exact_reference(weights,x,q):
    # Independent explicit enumeration with indexed one-hot sums.
    xx=GRID[x];target=GRID[x,q];n=len(x);ix=np.arange(n)
    def ap(name,ctx):
        w=weights['alpha_'+name][ctx]
        return probs(w[:,12,:]+w[ix,xx[:,0],:]+w[ix,4+xx[:,1],:]+w[ix,8+xx[:,2],:])
    def bp(name,ctx):return probs(weights['beta_'+name][ctx,0,:])
    pQ=bp('question',q);v=np.zeros(n)
    v+=pQ[:,3]*bp('guess',19*q)[ix,target]
    for t in (0,1,2):
        pA=ap('a1',np.full(n,t))
        for a in (0,1):
            pC=bp('cont',6*q+2*t+a);prefix=pQ[:,t]*pA[:,a]
            v+=prefix*pC[:,0]*bp('guess',19*q+1+2*t+a)[ix,target]
            pB=ap('a2',np.full(n,2*t+a))
            for b in (0,1):
                v+=prefix*pC[:,1]*pB[:,b]*bp('guess',19*q+7+4*t+2*a+b)[ix,target]
    return float(v.mean())

def exact_check(tape,case,split):
    with np.load(tape,allow_pickle=False) as z:
        m=z['mass'];c=z['correct'];x=z['x'];q=z['q']
        req(m.shape==(case['steps'],144,19) and c.shape==m.shape,'exact path shape')
        req(np.all(np.isfinite(m)) and np.all(m>=0) and np.allclose(m.sum(2),1,atol=1e-12),'exact mass normalization')
        req(np.all(np.isfinite(c)) and np.all((c>=0)&(c<=1)),'correct probability')
        req(np.allclose((m*c).sum(2).mean(1),z['expected'],atol=1e-12),'expected reward replay')
        req(np.allclose(z['expected'],case['curve'],atol=1e-12),'exact learning curve')
        req(x.tolist()==[i for i in split['train'] for _ in range(3)] and q.tolist()==list(range(3))*48,'exact locked split')
        w={k.removeprefix('initial_'):z[k].copy() for k in z.files if k.startswith('initial_')}
        ref=exact_reference(w,x,q);req(abs(ref-float(z['expected'][0]))<1e-11,'initial exact reference')
        rng=np.random.default_rng(case['seed']+700000);nchecks=0;worst=0.
        for k,arr in sorted(w.items()):
            for _ in range(2):
                at=np.unravel_index(int(rng.integers(arr.size)),arr.shape);old=float(arr[at]);eps=1e-5
                arr[at]=old+eps;plus=exact_reference(w,x,q);arr[at]=old-eps;minus=exact_reference(w,x,q);arr[at]=old
                err=abs((plus-minus)/(2*eps)-float(z['grad_'+k][at]));req(err<1e-7,'exact finite difference gradient');worst=max(worst,err);nchecks+=1
    return nchecks,worst

def oracle(split):
    # Uniform full-grid 32-message upper bound: at most one exact tuple per cluster;
    # every other state incurs >=1 query error, so at least 64-32 errors of 192.
    hits=0
    for x in range(64):
        a,b,c=map(int,GRID[x]);m=8*a+2*b+c//2
        pred=(m//8,(m//2)%4,2*(m%2))
        hits+=sum(pred[j]==GRID[x,j] for j in range(3))
    req(hits==160,'one-way constructive oracle')
    # Interactive engineered protocol sends q (2 bits), high bit, continue flag, low bit.
    req(all(((int(GRID[x,q])>>1)*2+(int(GRID[x,q])&1))==GRID[x,q] for x in range(64) for q in range(3)),'interactive oracle')
    def nochannel(ids):
        return sum(max(np.bincount(GRID[ids,j],minlength=4)) for j in range(3))/(3*len(ids))
    return {'full_grid_oneway32_optimum':hits/192,'full_grid_interactive_engineered':1.0,'test_no_channel_bayes':nochannel(split['test']),'train_no_channel_bayes':nochannel(split['train'])}

def main():
    out=pathlib.Path(sys.argv[1]);config=json.loads(pathlib.Path(sys.argv[2]).read_text());cases=json.loads((out/'cases.json').read_text());summary=json.loads((out/'summary.json').read_text())
    req(digest((out/'cases.json').read_bytes())==summary['cases_sha256'],'cases hash')
    req({(r['geometry'],r['arm'],r['seed']) for r in cases}=={(g,a,s) for g in config['splits'] for a in config['arms'] for s in config['seeds']},'case inventory')
    req(len(cases)==len(config['splits'])*len(config['arms'])*len(config['seeds']),'duplicate cases')
    events=0;frozen=0;grad=0;worst=0.;metrics_checks=0;interfaces=0
    for case in cases:
        arm=case['arm'];split=config['splits'][case['geometry']];seed=case['seed']
        for k in ('training','model','eval'):
            req(digest((out/case[k+'_file']).read_bytes())==case[k+'_sha256'],'artifact hash '+k)
        if case['sampled']:
            req(case['interface_attack']=='PASS' and case['process_ids'][0]!=case['process_ids'][1],'worker isolation')
            interfaces+=2
            raw=gzip.decompress((out/case['training_file']).read_bytes());req(digest(raw)==case['raw_wire_sha256'],'raw wire hash')
            e=np.frombuffer(raw,dtype=np.uint8).reshape(-1,13);req(len(e)==case['steps']*case['batch'],'episode count')
            validate_wire(e,arm,'normal');req(np.all(np.isin(e[:,0],split['train'])),'training test leakage')
            rng=np.random.default_rng(case['environment_seed'])
            for offset in range(0,len(e),case['batch']):
                n=case['batch'];batch=e[offset:offset+n];req(np.array_equal(batch[:,0],rng.choice(split['train'],size=n)) and np.array_equal(batch[:,1],rng.integers(0,3,n)),'environment RNG replay')
            req(np.allclose(e[:,10].reshape(case['steps'],case['batch']).mean(1),case['curve']),'training curve replay')
            events+=len(e)
        else:
            req(arm=='exact_expectation' and case['process_ids'][0]==case['process_ids'][1],'centralized classification')
            n,w=exact_check(out/case['training_file'],case,split);grad+=n;worst=max(worst,w)
        model=json.loads((out/case['model_file']).read_text());ev=json.loads((out/case['eval_file']).read_text())
        req(ev==case['eval_events'] and case['frozen_eval']=='PASS','evaluation artifact mismatch')
        for intervention,rows in ev.items():
            e=np.array(rows,dtype=np.uint8);validate_wire(e,arm,intervention)
            req(len(e)==192 and set(map(tuple,e[:,:2]))==set(itertools.product(range(64),range(3))),'evaluation coverage')
            frozen+=frozen_replay(model,e,arm)
            for name,ids in [('train',split['train']),('test',split['test']),('full',list(range(64)))]:
                selected=[r for r in rows if r[0] in ids];n=len(selected)
                expected={'accuracy':sum(r[10] for r in selected)/n,'forward_bits':sum(r[11] for r in selected)/n,'reverse_bits':sum(r[12] for r in selected)/n,'mean_total_bits':sum(r[11]+r[12] for r in selected)/n,'episodes':n}
                req(all(abs(expected[k]-case['metrics'][intervention][name][k])<1e-12 for k in expected),'independent metrics')
                metrics_checks+=len(expected)
    result={'result':'PASS','cases':len(cases),'training_events_audited':events,'frozen_eval_events_replayed':frozen,'metrics_checked':metrics_checks,'interface_rejections':interfaces,'finite_difference_checks':grad,'max_gradient_error':worst,'oracles':{k:oracle(v) for k,v in config['splits'].items()},'scope':'independent reference code, same runner; OS side channels and external independence not qualified'}
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print('M2_VERIFY '+json.dumps(result,separators=(',',':')),flush=True)
if __name__=='__main__':main()
