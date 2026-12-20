"""Finite-channel rate/distortion experiment with explicit binary wire."""
import hashlib,itertools,json,math,pathlib,subprocess,sys,time
import numpy as np
X=np.array(list(itertools.product(range(4),repeat=3)),dtype=np.int64)
TRAIN=np.flatnonzero(X.sum(1)%4!=0);TEST=np.flatnonzero(X.sum(1)%4==0)
FEATURE=np.concatenate((np.eye(4)[X].reshape(64,12),np.ones((64,1))),axis=1)
# Interleaved high attribute bits, then low attribute bits.
SOURCE=np.concatenate((X>>1,X&1),axis=1)
def pack(x):return x@np.array([1<<j for j in range(x.shape[-1])],dtype=np.int64)
def unpack(v,b):return ((np.asarray(v)[...,None]>>np.arange(b))&1).astype(np.int64)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,separators=(',',':'))+'\n')
def softmax(z):
    x=np.exp(z-z.max(axis=-1,keepdims=True));return x/x.sum(axis=-1,keepdims=True)
def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-40,40)))
def channel_input(msg,mask,kind):
    if kind=='bsc':rx=msg^mask;er=np.zeros_like(mask)
    elif kind=='erasure':rx=msg*(1-mask);er=mask
    else:rx=msg;er=np.zeros_like(mask)
    return np.concatenate(((2*rx-1)*(1-er),er,np.ones((*msg.shape[:-1],1))),axis=-1),rx
def init(b,arch,h,rng):
    k=2**b if arch=='categorical' else b
    return {'sender':rng.normal(0,.1,(13,k)),'w':rng.normal(0,.15,(2*b+1,h)),'v':rng.normal(0,.15,(h,12)),'bias':np.zeros(12)}
def decoder(x,p):
    h=np.tanh(x@p['w']);return softmax((h@p['v']+p['bias']).reshape(-1,3,4)),h
def sampled_sender(feat,p,arch,b,rng):
    z=feat@p['sender']
    if arch=='categorical':
        q=softmax(z);u=rng.random(len(q));m=np.minimum((np.cumsum(q,axis=1)<u[:,None]).sum(1),q.shape[1]-1)
        bits=unpack(m,b);diff=-q;diff[np.arange(len(q)),m]+=1
    else:
        q=sigmoid(z);bits=(rng.random(q.shape)<q).astype(np.int64);diff=bits-q
    return bits,diff
def frozen_sender(feat,p,arch,b):
    z=feat@p['sender'];return unpack(z.argmax(1),b) if arch=='categorical' else (z>=0).astype(np.int64)
def train(b,arch,kind,seed,cfg):
    rng=np.random.default_rng(seed+100*b);prng=np.random.default_rng(seed+100*b+100000);crng=np.random.default_rng(seed+100*b+200000)
    p=init(b,arch,cfg['decoder_hidden'],prng);initial={k:v.copy() for k,v in p.items()};mom={k:np.zeros_like(v) for k,v in p.items()};sq={k:np.zeros_like(v) for k,v in p.items()};rows=[];curve=[];first=None
    for t in range(1,cfg['steps']+1):
        ids=rng.choice(TRAIN,size=cfg['batch']);feat=FEATURE[ids];target=X[ids];n=len(ids)
        bits,diff=sampled_sender(feat,p,arch,b,prng);mask=(crng.random(bits.shape)<cfg['noise_probability']).astype(np.int64) if kind!='clean' else np.zeros_like(bits)
        z,rx=channel_input(bits,mask,kind);q,h=decoder(z,p);correct=q[np.arange(n)[:,None],np.arange(3)[None,:],target]
        reward=correct.mean(1);adv=reward-reward.mean();g={'sender':feat.T@(diff*adv[:,None])/n}
        delta=-q;delta[np.arange(n)[:,None],np.arange(3)[None,:],target]+=1;delta=delta.reshape(n,12)/(3*n)
        g['v']=h.T@delta;g['bias']=delta.sum(0);g['w']=z.T@((delta@p['v'].T)*(1-h*h))
        if t==1:first={'ids':ids.copy(),'bits':bits.copy(),'mask':mask.copy(),'reward':reward.copy(),**{'grad_'+k:v.copy() for k,v in g.items()}}
        pred=decoder(z,p)[0].argmax(2)
        rows.append(np.column_stack((ids,pack(bits),pack(mask),pack(rx),pred,correct)))
        curve.append(float(reward.mean()))
        for k in p:
            mom[k]=.9*mom[k]+.1*g[k];sq[k]=.999*sq[k]+.001*g[k]**2;p[k]+=cfg['learning_rate']*(mom[k]/(1-.9**t))/(np.sqrt(sq[k]/(1-.999**t))+1e-8)
            assert np.isfinite(p[k]).all()
    return p,np.concatenate(rows),curve,initial,first

def mask_plan(b,kind,seed,p):
    if kind=='clean':return np.zeros((1,b),dtype=np.int64),np.ones(1),'exact'
    if b<=8:
        masks=unpack(np.arange(2**b),b);k=masks.sum(1);w=p**k*(1-p)**(b-k);return masks,w,'exact'
    rng=np.random.default_rng(seed+100*b+300000+(kind=='erasure')*10000);masks=(rng.random((512,b))<p).astype(np.int64);return masks,np.full(512,1/512),'mc_common_masks'
def eval_metrics(pred,ids,mask,w,kind,b):
    target=X[ids,None,:];good=pred==target;bits=np.concatenate((pred>>1,pred&1),axis=-1);true=SOURCE[ids,None,:]
    return {'exact_accuracy':float((good.all(-1)*w).sum(1).mean()),'attribute_distortion':float(1-(good.mean(-1)*w).sum(1).mean()),'bit_error':float(((bits!=true).mean(-1)*w).sum(1).mean()),'corruption_rate':float((mask.mean(1)*w).sum()),'transmitted_bits':b,'erasure_rate':float((mask.mean(1)*w).sum()) if kind=='erasure' else 0.}
def diversity(bits):
    msg=pack(bits);q=np.bincount(msg)/len(msg);pairs=[np.mean(bits[i]!=bits[j]) for i in range(len(bits)) for j in range(i)]
    return {'entropy_bits':float(-(q[q>0]*np.log2(q[q>0])).sum()),'distinct_codewords':int(len(set(msg))),'mean_pairwise_normalized_hamming':float(np.mean(pairs))}
def eval_model(p,b,arch,seed,cfg):
    bits=frozen_sender(FEATURE,p,arch,b);results={};tapes={'bits':bits}
    for kind in cfg['eval_channels']:
        masks,w,mode=mask_plan(b,kind,seed,cfg['noise_probability']);n=len(masks);wire=np.broadcast_to(bits[:,None,:],(64,n,b));m=np.broadcast_to(masks[None,:,:],wire.shape)
        z,rx=channel_input(wire,m,kind);pred=decoder(z.reshape(-1,2*b+1),p)[0].argmax(2).reshape(64,n,3)
        results[kind]={'mode':mode,'mask_count':n,'train':eval_metrics(pred[TRAIN],TRAIN,masks,w,kind,b),'test':eval_metrics(pred[TEST],TEST,masks,w,kind,b),'full':eval_metrics(pred,np.arange(64),masks,w,kind,b)}
        tapes[kind+'_masks']=masks;tapes[kind+'_weights']=w;tapes[kind+'_pred']=pred;tapes[kind+'_rx']=pack(rx)
    return results,tapes,diversity(bits[TEST])
def bit_success(r,kind,p):
    if not r:return .5
    if kind=='clean':return 1.
    if kind=='erasure':return 1-.5*p**r
    return sum(math.comb(r,k)*p**k*(1-p)**(r-k)*(1 if k<r/2 else .5 if k==r/2 else 0) for k in range(r+1))
def allocation_score(b,k,kind,p):
    reps=[sum(j%k==i for j in range(b)) for i in range(6)]
    a=[bit_success(r,kind,p) for r in reps];return float(np.mean([a[j]*a[j+3] for j in range(3)])),float(np.prod(a))
def engineered(b,k,kind,masks):
    bits=SOURCE[:,np.arange(b)%k];wire=np.broadcast_to(bits[:,None,:],(64,len(masks),b));m=np.broadcast_to(masks[None,:,:],wire.shape);_,rx=channel_input(wire,m,kind);decoded=np.zeros((64,len(masks),6),dtype=int)
    for i in range(k):
        loc=np.flatnonzero(np.arange(b)%k==i);available=1-m[:,:,loc] if kind=='erasure' else np.ones_like(rx[:,:,loc]);votes=(rx[:,:,loc]*available).sum(2);decoded[:,:,i]=(2*votes>available.sum(2)).astype(int)
    return bits,2*decoded[:,:,:3]+decoded[:,:,3:]
def control_cases(b,seed,cfg):
    r=[]
    for kind in cfg['eval_channels']:
        masks,w,mode=mask_plan(b,kind,seed,cfg['noise_probability'])
        for arm in ['fixed','adaptive']:
            k=min(6,b) if arm=='fixed' else max(range(1,min(6,b)+1),key=lambda j:(allocation_score(b,j,kind,cfg['noise_probability'])[0],j))
            bits,pred=engineered(b,k,kind,masks);analytic=allocation_score(b,k,kind,cfg['noise_probability'])
            r.append({'budget':b,'seed':seed,'channel':kind,'arm':arm,'retained_bits':k,'mode':mode,'uniform_full_analytic_attribute_accuracy':analytic[0],'uniform_full_analytic_exact_accuracy':analytic[1],'metrics':{name:eval_metrics(pred[ids],ids,masks,w,kind,b) for name,ids in [('train',TRAIN),('test',TEST),('full',np.arange(64))]},'diversity':diversity(bits[TEST])})
    return r
def main():
    conf=pathlib.Path(sys.argv[1]);cfg=json.loads(conf.read_text());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False);start=time.monotonic();cases=[];controls=[]
    for b,seed in itertools.product(cfg['budgets'],cfg['seeds']):controls.extend(control_cases(b,seed,cfg))
    for b,arch,kind,seed in itertools.product(cfg['budgets'],cfg['architectures'],cfg['train_channels'],cfg['seeds']):
        ts=time.monotonic();p,raw,curve,initial,first=train(b,arch,kind,seed,cfg);metrics,tape,div=eval_model(p,b,arch,seed,cfg);key=f'{b}_{arch}_{kind}_{seed}';model=out/(key+'_model.npz');training=out/(key+'_train.npz');evaluation=out/(key+'_eval.npz')
        np.savez_compressed(model,**p);np.savez_compressed(training,rows=raw,curve=np.array(curve),**{'init_'+k:v for k,v in initial.items()},**{'first_'+k:v for k,v in first.items()});np.savez_compressed(evaluation,**tape)
        case={'budget':b,'architecture':arch,'train_channel':kind,'seed':seed,'params':sum(v.size for v in p.values()),'exposures':len(raw),'train_corruption_rate':float(unpack(raw[:,2].astype(int),b).mean()),'curve':curve,'metrics':metrics,'diversity':div,'files':{x.name:sha(x) for x in (model,training,evaluation)},'seconds':time.monotonic()-ts};cases.append(case);print('M4_CASE '+json.dumps(case,separators=(',',':')),flush=True)
    no_channel={name:eval_metrics(np.broadcast_to(X[TRAIN[0]],(len(ids),1,3)),ids,np.zeros((1,1),dtype=int),np.ones(1),'clean',0) for name,ids in [('train',TRAIN),('test',TEST),('full',np.arange(64))]}
    write(out/'controls.json',controls);write(out/'cases.json',cases)
    info={'gate':'M4','phase':cfg['phase'],'cases':len(cases),'engineered_control_cases':len(controls),'no_channel_trainmode':no_channel,'exposures':sum(c['exposures'] for c in cases),'config_sha256':sha(conf),'source_sha256':sha(pathlib.Path(__file__)),'cases_sha256':sha(out/'cases.json'),'controls_sha256':sha(out/'controls.json'),'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'duration_seconds':time.monotonic()-start,'training_columns':['state','sent_index','mask_index','received_index','pred_a','pred_b','pred_c','p_correct_a','p_correct_b','p_correct_c'],'limitations':['Model-assisted decoder supervision; not strict reward-only.','Categorical and quantized latent parameter counts not matched; identical cases and wire budget.','For 12-bit noisy evaluation common 512 masks across states and arms, Monte Carlo estimate.','Adaptive engineered allocation uses assumed known noise and uniform prior, no test label fit.','No interactive retransmission or universal robustness claim.']};write(out/'summary.json',info);print('M4_SUMMARY '+json.dumps(info,separators=(',',':')),flush=True);print('M4_CONTROLS '+json.dumps(controls,separators=(',',':')),flush=True)
if __name__=='__main__':main()
