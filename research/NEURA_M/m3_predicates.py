"""Model-assisted finite graph/set communication, factorial CPU experiment."""
import hashlib,itertools,json,math,pathlib,subprocess,sys,time
import numpy as np
from m3_dataset import build
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,separators=(',',':'))+'\n')
def softmax(z):
    t=np.exp(z-z.max(axis=1,keepdims=True));return t/t.sum(1,keepdims=True)
def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-40,40)))

def init(arch,rng):
    # 7x32 + 32x16 versus 35x14 + 14x16: close, not exact parameter match.
    d,h=(7,32) if arch=='invariant' else (35,14)
    return {'w':rng.normal(0,.15,(d,h)),'b':np.zeros(h),'v':rng.normal(0,.15,(h,16)),'c':np.zeros(16),'decoder':rng.normal(0,.15,(16,4))}
def forward(x,p,arch,domain):
    if arch=='invariant':
        mask=x[:,:,1] if domain=='graph' else x[:,:,3]
        h=np.tanh(x@p['w']+p['b']);pool=(h*mask[:,:,None]).sum(1)
    else:
        mask=None;h=np.tanh(x.reshape(len(x),35)@p['w']+p['b']);pool=h
    return softmax(pool@p['v']+p['c']),h,pool,mask
def gradient(x,y,p,arch,domain,obj):
    msg,h,pool,mask=forward(x,p,arch,domain);dec=sigmoid(p['decoder'])
    yy=y[:,None,:];dd=dec[None,:,:]
    correct=yy*dd+(1-yy)*(1-dd)
    if obj=='sparse_exact':
        r=correct.prod(2);dr=r[:,:,None]*(yy-dd)
    else:
        r=correct.mean(2);dr=correct*(yy-dd)/4
    expected=(msg*r).sum(1)
    dz=msg*(r-expected[:,None])/len(x)
    g={'v':pool.T@dz,'c':dz.sum(0),'decoder':(msg[:,:,None]*dr).mean(0)}
    dh=dz@p['v'].T
    if arch=='invariant':
        dz1=dh[:,None,:]*(1-h*h)*mask[:,:,None]
        g['w']=np.einsum('bnd,bnh->dh',x,dz1);g['b']=dz1.sum((0,1))
    else:
        dz1=dh*(1-h*h);g['w']=x.reshape(len(x),35).T@dz1;g['b']=dz1.sum(0)
    return expected.mean(),g
def reorder(x,n,rng):
    z=x.copy()
    for i,k in enumerate(n):z[i,:k]=x[i,rng.permutation(k)]
    return z
def metrics(y,p):
    correct=(y==p)
    ba=[]
    for j in range(4):
        if len(set(y[:,j]))==2:ba.append(float((correct[y[:,j]==0,j].mean()+correct[y[:,j]==1,j].mean())/2))
        else:ba.append(None)
    return {'n':len(y),'exact':float(correct.all(1).mean()),'bit_accuracy':float(correct.mean()),'balanced_by_predicate':ba,'balanced_mean':float(np.mean([b for b in ba if b is not None])) if any(b is not None for b in ba) else None,'prevalence':y.mean(0).tolist()}
def entropy(m):
    q=np.bincount(m,minlength=16)/len(m);return float(-(q[q>0]*np.log2(q[q>0])).sum())
def mode(y):
    count=np.bincount(y@np.array([8,4,2,1]),minlength=16);i=int(count.argmax());return np.array([(i>>j)&1 for j in [3,2,1,0]])
def run_case(cfg,domain,rows,arch,schedule,obj,seed,out):
    start=time.monotonic();rng=np.random.default_rng(seed+(10000 if domain=='set' else 0))
    x=np.array([r['x'] for r in rows]);y=np.array([r['y'] for r in rows]);n=np.array([r['n'] for r in rows]);split=np.array([r['split'] for r in rows])
    train=np.flatnonzero(split=='train');easy=np.flatnonzero((split=='train')&(n==3))
    params=init(arch,rng);initial={k:v.copy() for k,v in params.items()};mom={k:np.zeros_like(v) for k,v in params.items()};sq={k:np.zeros_like(v) for k,v in params.items()}
    key=f'{domain}_{arch}_{schedule}_{obj}_{seed}';curve=[];tape=[];perms=[];first=None
    for step in range(1,cfg['steps']+1):
        pool=easy if schedule=='curriculum' and step<=cfg['steps']//2 else train
        ids=rng.choice(pool,size=cfg['batch']);xx=reorder(x[ids],n[ids],rng)
        r,g=gradient(xx,y[ids],params,arch,domain,obj)
        if step==1:first=(xx.copy(),y[ids].copy(),{k:v.copy() for k,v in g.items()})
        assert np.isfinite(r)
        curve.append(float(r));tape.append(ids);perms.append(xx)
        for k in params:
            mom[k]=.9*mom[k]+.1*g[k];sq[k]=.999*sq[k]+.001*g[k]**2
            params[k]+=cfg['learning_rate']*(mom[k]/(1-.9**step))/(np.sqrt(sq[k]/(1-.999**step))+1e-8)
            assert np.isfinite(params[k]).all()
    trainmode=mode(y[train]);allmetrics={};ev={}
    # Frozen decoder, distinct relabeling and random-message seeds.
    erng=np.random.default_rng(seed+1000000)
    for s in sorted(set(split)):
        ids=np.flatnonzero(split==s);yy=y[ids];xx=x[ids];relabel=reorder(xx,n[ids],erng)
        msg=forward(xx,params,arch,domain)[0].argmax(1);m2=forward(relabel,params,arch,domain)[0].argmax(1);dec=(params['decoder']>=0).astype(int);p=dec[msg];p2=dec[m2];random_msg=erng.integers(16,size=len(ids));constant=np.full(len(ids),int(np.bincount(msg,minlength=16).argmax()))
        # Constant selected by training mode, not the held-out message histogram.
        trmsg=forward(x[train],params,arch,domain)[0].argmax(1);constant[:]=np.bincount(trmsg,minlength=16).argmax()
        allmetrics[s]={'normal':metrics(yy,p),'relabel':metrics(yy,p2),'random_message':metrics(yy,dec[random_msg]),'constant_message':metrics(yy,dec[constant]),'no_channel_trainmode':metrics(yy,np.broadcast_to(trainmode,yy.shape)),'no_channel_test_oracle_exact':metrics(yy,np.broadcast_to(mode(yy),yy.shape))['exact'],'message_relabel_agreement':float((msg==m2).mean()),'prediction_relabel_agreement':float((p==p2).all(1).mean()),'message_entropy_bits':entropy(msg),'fixed_wire_bits':4}
        ev[s]={'ids':ids.tolist(),'message':msg.tolist(),'relabel_message':m2.tolist(),'random_message':random_msg.tolist(),'constant_message':constant.tolist(),'prediction':p.tolist(),'relabel_prediction':p2.tolist(),'relabel_x':relabel.tolist(),'trainmode':trainmode.tolist()}
    model=out/(key+'_model.json');write(model,{k:v.tolist() for k,v in params.items()})
    tape_file=out/(key+'_tape.npz')
    np.savez_compressed(tape_file,ids=np.asarray(tape),x=np.asarray(perms),curve=np.array(curve),first_x=first[0],first_y=first[1],**{'init_'+k:v for k,v in initial.items()},**{'grad_'+k:v for k,v in first[2].items()})
    eval_file=out/(key+'_eval.json');write(eval_file,ev)
    result={'domain':domain,'architecture':arch,'schedule':schedule,'objective':obj,'seed':seed,'params':sum(v.size for v in params.values()),'exposures':cfg['steps']*cfg['batch'],'exact_message_evaluations':16*cfg['steps']*cfg['batch'],'curve':curve,'metrics':allmetrics,'files':{p.name:sha(p) for p in (model,tape_file,eval_file)},'seconds':time.monotonic()-start}
    print('M3_CASE '+json.dumps(result,separators=(',',':')),flush=True);return result
def main():
    conf=pathlib.Path(sys.argv[1]);cfg=json.loads(conf.read_text());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();data=build(cfg);ds=out/'dataset.json';write(ds,data)
    result=[]
    for domain,arch,schedule,obj,seed in itertools.product(cfg['domains'],cfg['architecture'],cfg['schedule'],cfg['objective'],cfg['seeds']):
        result.append(run_case(cfg,domain,data[domain],arch,schedule,obj,seed,out))
    cases=out/'cases.json';write(cases,result)
    summary={}
    for domain in cfg['domains']:
        summary[domain]={}
        for arch,schedule,obj in itertools.product(cfg['architecture'],cfg['schedule'],cfg['objective']):
            arm=[c for c in result if (c['domain'],c['architecture'],c['schedule'],c['objective'])==(domain,arch,schedule,obj)]
            summary[domain]['/'.join((arch,schedule,obj))]={s:{i:float(np.mean([c['metrics'][s]['normal'][i] for c in arm])) if all(c['metrics'][s]['normal'][i] is not None for c in arm) else None for i in ['exact','balanced_mean','bit_accuracy']} for s in arm[0]['metrics']}
    info={'gate':'M3','phase':cfg['phase'],'cases':len(result),'total_exposures':sum(c['exposures'] for c in result),'exact_message_evaluations':sum(c['exact_message_evaluations'] for c in result),'dataset_sha256':sha(ds),'config_sha256':sha(conf),'source_sha256':sha(pathlib.Path(__file__)),'dataset_source_sha256':sha(pathlib.Path(__file__).with_name('m3_dataset.py')),'cases_sha256':sha(cases),'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'duration_seconds':time.monotonic()-start,'dataset_counts':{d:{s:sum(r['split']==s for r in rows) for s in sorted({r['split'] for r in rows})} for d,rows in data.items()},'summary':summary,'limitations':['Centralized exact model-assisted expectation, not independent reward-only agents.','Supplied graph local descriptors and set membership; no concept discovery claim.','Directed asymmetric relation-family transfer, not invention of new predicate meanings.','Four predicates only, not graph reconstruction.','Parameter counts approximate, actual counts logged; curriculum changes training distribution.','Some motif predicates may have only one class; balanced accuracy undefined per such predicate.']}
    write(out/'summary.json',info);print('M3_SUMMARY '+json.dumps(info,separators=(',',':')),flush=True)
if __name__=='__main__':main()
