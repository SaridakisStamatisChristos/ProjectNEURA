"""Independent reference for wire corruption, decoding, exact finite masks and local gradients."""
import hashlib,itertools,json,math,pathlib,sys
import numpy as np
X=np.array([[a,b,c] for a in range(4) for b in range(4) for c in range(4)])
TRAIN=np.array([i for i,x in enumerate(X) if sum(x)%4]);TEST=np.array([i for i,x in enumerate(X) if not sum(x)%4]);SPLITS={'train':TRAIN,'test':TEST,'full':np.arange(64)}
SOURCE=np.column_stack([X[:,j]//2 for j in range(3)]+[X[:,j]%2 for j in range(3)])
FEATURE=np.array([[int(v==k) for v in x for k in range(4)]+[1] for x in X])
def req(ok,msg):
    if not ok:raise AssertionError(msg)
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bits(v,b):return np.stack([(v//(2**j))%2 for j in range(b)],axis=-1)
def pack(x):return sum(x[...,j]*(2**j) for j in range(x.shape[-1]))
def wire(x,m,kind):
    if kind=='bsc':r=(x+m)%2;e=np.zeros_like(m)
    elif kind=='erasure':r=np.where(m,0,x);e=m
    else:r=x;e=np.zeros_like(m)
    f=np.concatenate((np.where(e,0,2*r-1),e,np.ones((*r.shape[:-1],1))),axis=-1);return r,f
def logits(f,p):
    z=np.einsum('...i,ij->...j',f,p['w']);h=np.tanh(z);o=np.einsum('...i,ij->...j',h,p['v'])+p['bias'];return o.reshape(*f.shape[:-1],3,4)
def probs(z):
    z=z-z.max(axis=-1,keepdims=True);q=np.exp(z);return q/q.sum(axis=-1,keepdims=True)
def compare(a,b):
    req(set(a)==set(b),'metric keys')
    for k in a:req(abs(a[k]-b[k])<1e-10,'metric mismatch '+k)
def metrics(pred,ids,m,w,kind,b):
    y=X[ids];total=0.;attr=0.;be=0.
    for j in range(3):
        attr+=float(((pred[:,:,j]==y[:,None,j])*w).sum())/(3*len(ids))
        for shift in range(2):be+=float(((((pred[:,:,j]//2**shift)%2)!=((y[:,None,j]//2**shift)%2))*w).sum())/(6*len(ids))
    total=float((np.all(pred==y[:,None,:],axis=2)*w).sum()/len(ids));rate=float(np.dot(m.sum(1)/m.shape[1],w))
    return {'exact_accuracy':total,'attribute_distortion':1-attr,'bit_error':be,'corruption_rate':rate,'transmitted_bits':b,'erasure_rate':rate if kind=='erasure' else 0.}
def mask_audit(m,w,b,kind,seed,p):
    req(m.ndim==2 and m.shape[1]==b and np.all((m==0)|(m==1)) and abs(w.sum()-1)<1e-10 and np.all(w>=0),'mask domain')
    if kind=='clean':req(len(m)==1 and not m.any() and w[0]==1,'clean mask')
    elif b<=8:
        req(len(m)==2**b and len(set(pack(m)))==2**b,'exact mask coverage')
        ref=np.array([math.prod(p if q else (1-p) for q in row) for row in m]);req(np.allclose(w,ref,rtol=0,atol=1e-12),'exact mask probability')
    else:
        rng=np.random.default_rng(seed+100*b+300000+(kind=='erasure')*10000);ref=(rng.random((512,b))<p).astype(int);req(np.array_equal(ref,m) and np.all(w==1/512),'MC mask replay')
def finite_grad(t,p,b,arch,kind):
    ids=t['first_ids'];sent=t['first_bits'];m=t['first_mask'];reward=t['first_reward'];f=wire(sent,m,kind)[1];y=X[ids];feat=FEATURE[ids];n=len(ids)
    q=probs(logits(f,p));correct=q[np.arange(n)[:,None],np.arange(3)[None,:],y];req(np.allclose(correct.mean(1),reward,atol=1e-12),'first reward reference')
    adv=reward-reward.mean()
    def receiver():return float(np.log(probs(logits(f,p))[np.arange(n)[:,None],np.arange(3)[None,:],y]).mean())
    def sender():
        z=feat@p['sender']
        if arch=='categorical':lp=np.log(probs(z)[np.arange(n),pack(sent)])
        else:lp=(sent*z-np.logaddexp(0,z)).sum(1)
        return float(np.mean(lp*adv))
    worst=0.;count=0
    for k,a in p.items():
        fn=sender if k=='sender' else receiver
        for j in (0,a.size//2,a.size-1):
            old=a.flat[j];a.flat[j]=old+1e-5;up=fn();a.flat[j]=old-1e-5;dn=fn();a.flat[j]=old
            err=abs((up-dn)/2e-5-t['first_grad_'+k].flat[j]);worst=max(worst,float(err));req(err<1e-7,'finite difference '+k);count+=1
    return count,worst
def oracle_prob(r,kind,p):
    if not r:return .5
    if kind=='clean':return 1.
    # Enumerate binary corruption vectors, independent of trainer binomial formula.
    s=0.
    for errors in itertools.product((0,1),repeat=r):
        k=sum(errors);w=math.prod(p if e else 1-p for e in errors)
        success=(.5 if k==r else 1.) if kind=='erasure' else (1. if 2*k<r else .5 if 2*k==r else 0.)
        s+=w*success
    return s
def allocation(b,k,kind,p):
    a=[oracle_prob(len([j for j in range(b) if j%k==i]),kind,p) for i in range(6)]
    return sum(a[i]*a[i+3] for i in range(3))/3,math.prod(a)
def main():
    out=pathlib.Path(sys.argv[1]);conf=pathlib.Path(sys.argv[2]);cfg=read(conf);cases=read(out/'cases.json');controls=read(out/'controls.json');summary=read(out/'summary.json');pnoise=cfg['noise_probability']
    req(sha(conf)==summary['config_sha256'] and sha(out/'cases.json')==summary['cases_sha256'] and sha(out/'controls.json')==summary['controls_sha256'],'top-level hash')
    ex=set(itertools.product(cfg['budgets'],cfg['architectures'],cfg['train_channels'],cfg['seeds']));req(len(cases)==len(ex) and {(c['budget'],c['architecture'],c['train_channel'],c['seed']) for c in cases}==ex,'case coverage')
    train_count=0;eval_count=0;grad_count=0;maxerr=0.;exact_checks=0;plans={}
    for c in cases:
        b,arch,kind,seed=[c[k] for k in ['budget','architecture','train_channel','seed']];key=f'{b}_{arch}_{kind}_{seed}'
        for f,d in c['files'].items():req(sha(out/f)==d,'artifact file hash')
        with np.load(out/(key+'_model.npz'),allow_pickle=False) as t:p={k:t[k] for k in t.files}
        req(sum(a.size for a in p.values())==c['params'],'parameter count')
        with np.load(out/(key+'_train.npz'),allow_pickle=False) as t:
            rows=t['rows'];req(rows.shape==(cfg['steps']*cfg['batch'],10),'train shape');ids=rows[:,0].astype(int);req(np.all(np.isin(ids,TRAIN)),'train/test leak')
            sent,mask,rx=[rows[:,j].astype(int) for j in (1,2,3)];req(all(np.all((v>=0)&(v<2**b)) for v in (sent,mask,rx)),'wire bounds')
            req(np.array_equal(pack(wire(bits(sent,b),bits(mask,b),kind)[0]),rx),'raw training wire mismatch')
            if kind=='clean':req(not np.any(mask),'clean training corruption')
            req(np.all((rows[:,4:7]>=0)&(rows[:,4:7]<4)) and np.all((rows[:,7:]>=0)&(rows[:,7:]<=1)),'prediction or reward domain')
            req(np.allclose(rows[:,7:].mean(1).reshape(cfg['steps'],cfg['batch']).mean(1),c['curve']) and np.allclose(t['curve'],c['curve']),'training reward curve')
            req(abs(bits(mask,b).mean()-c['train_corruption_rate'])<1e-10,'train corruption rate')
            rng=np.random.default_rng(seed+100*b);crng=np.random.default_rng(seed+100*b+200000)
            for i in range(cfg['steps']):
                sl=slice(i*cfg['batch'],(i+1)*cfg['batch']);req(np.array_equal(rng.choice(TRAIN,size=cfg['batch']),ids[sl]),'state RNG replay')
                if kind!='clean':req(np.array_equal((crng.random((cfg['batch'],b))<pnoise).astype(int),bits(mask[sl],b)),'corruption RNG replay')
            initial={k:t['init_'+k].copy() for k in p};n,err=finite_grad(t,initial,b,arch,kind);grad_count+=n;maxerr=max(maxerr,err);train_count+=len(rows)
        z=FEATURE@p['sender'];s=bits(z.argmax(1),b) if arch=='categorical' else (z>=0).astype(int)
        with np.load(out/(key+'_eval.npz'),allow_pickle=False) as t:
            req(np.array_equal(s,t['bits']),'frozen sender')
            for channel in cfg['eval_channels']:
                m=t[channel+'_masks'];w=t[channel+'_weights'];mask_audit(m,w,b,channel,seed,pnoise);pk=(b,seed,channel)
                if pk in plans:req(np.array_equal(plans[pk][0],m) and np.array_equal(plans[pk][1],w),'mask comparability')
                else:plans[pk]=(m.copy(),w.copy())
                ss=np.broadcast_to(s[:,None,:],(64,len(m),b));mm=np.broadcast_to(m[None,:,:],ss.shape);r,f=wire(ss,mm,channel);req(np.array_equal(pack(r),t[channel+'_rx']),'frozen received wire')
                pred=logits(f,p).argmax(-1);req(np.array_equal(pred,t[channel+'_pred']),'frozen decoder')
                for split,ii in SPLITS.items():compare(c['metrics'][channel][split],metrics(pred[ii],ii,m,w,channel,b))
                eval_count+=64*len(m)
        q=np.bincount(pack(s[TEST]))/len(TEST);h=-sum(v*math.log2(v) for v in q if v);pair=np.mean([np.mean(s[i]!=s[j]) for i,j in itertools.combinations(TEST,2)])
        req(abs(h-c['diversity']['entropy_bits'])<1e-10 and int(np.count_nonzero(q))==c['diversity']['distinct_codewords'] and abs(pair-c['diversity']['mean_pairwise_normalized_hamming'])<1e-10,'message diversity')
    exp=set(itertools.product(cfg['budgets'],cfg['seeds'],cfg['eval_channels'],['fixed','adaptive']));req(len(controls)==len(exp) and {(c['budget'],c['seed'],c['channel'],c['arm']) for c in controls}==exp,'control coverage')
    # Cache model-based allocations by budget/channel, not by seed.
    alloc={}
    for b in cfg['budgets']:
        for kind in cfg['eval_channels']:alloc[b,kind]=[allocation(b,k,kind,pnoise) for k in range(1,min(6,b)+1)]
    for c in controls:
        b,seed,kind,arm=[c[k] for k in ['budget','seed','channel','arm']];k=c['retained_bits'];ref=alloc[b,kind]
        if arm=='fixed':req(k==min(b,6),'fixed allocation')
        else:
            best=max(v[0] for v in ref);req(abs(ref[k-1][0]-best)<1e-10,'adaptive allocation not optimal')
        req(abs(ref[k-1][0]-c['uniform_full_analytic_attribute_accuracy'])<1e-10 and abs(ref[k-1][1]-c['uniform_full_analytic_exact_accuracy'])<1e-10,'analytic probability')
        m,w=plans[b,seed,kind];pred=np.zeros((64,len(m),6),dtype=int)
        for j in range(k):
            loc=[l for l in range(b) if l%k==j];truth=SOURCE[:,j,None,None];bad=m[None,:,loc]
            r=(truth+bad)%2 if kind=='bsc' else np.broadcast_to(truth,(64,len(m),len(loc)))
            available=1-bad if kind=='erasure' else np.ones_like(bad)
            pred[:,:,j]=(np.sum((2*r-1)*available,axis=2)>0).astype(int)
        decoded=2*pred[:,:,:3]+pred[:,:,3:]
        for split,ii in SPLITS.items():compare(c['metrics'][split],metrics(decoded[ii],ii,m,w,kind,b))
        if c['mode']=='exact':
            req(abs(1-c['metrics']['full']['attribute_distortion']-ref[k-1][0])<1e-10 and abs(c['metrics']['full']['exact_accuracy']-ref[k-1][1])<1e-10,'exact finite vs analytic control')
            exact_checks+=2
    for split,ii in SPLITS.items():compare(summary['no_channel_trainmode'][split],metrics(np.broadcast_to(X[TRAIN[0]],(len(ii),1,3)),ii,np.zeros((1,1)),np.ones(1),'clean',0))
    result={'result':'PASS','cases':len(cases),'engineered_control_cases':len(controls),'training_events_audited':train_count,'frozen_eval_replays':eval_count,'finite_difference_checks':grad_count,'max_gradient_error':maxerr,'analytic_vs_exact_control_checks':exact_checks,'common_mask_plans':len(plans),'scope':'independent reference code; same runner; local gradient and frozen replay, not independent full optimizer trajectory'}
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print('M4_VERIFY '+json.dumps(result,separators=(',',':')),flush=True)
if __name__=='__main__':main()
