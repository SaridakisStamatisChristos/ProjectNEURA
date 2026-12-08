"""Independent graph/set semantic, permutation, wire and numerical audit."""
import collections,hashlib,itertools as it,json,pathlib,sys
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise AssertionError(msg)
def read(p):return json.loads(p.read_text())
def graph_reference(r):
    a=r['a'];m=r['m'];n=r['n']
    require(len(a)==len(m)==n and all(len(row)==n for row in a),'graph dimensions')
    require(all(v in (0,1) for row in a for v in row) and all(v in (0,1) for v in m) and all(a[i][i]==0 for i in range(n)),'binary loopless graph')
    ident=min(''.join(map(str,[m[i] for i in p]+[a[i][j] for i in p for j in p])) for p in it.permutations(range(n)))
    y=[int(sum(a[i][j]*m[i]*m[j] for i in range(n) for j in range(n))>0),int(sum(a[i][j]*a[j][k]*a[k][i] for i in range(n) for j in range(n) for k in range(n))>0),int(any(sum(row)>1 for row in a)),sum(m)%2]
    x=[[m[i],1,sum(a[j][i] for j in range(n))/4,sum(a[i])/4,sum(a[j][i]*m[j] for j in range(n))/4,sum(a[i][j]*m[j] for j in range(n))/4,sum(a[i][j]*a[j][i] for j in range(n))/4] for i in range(n)]+[[0]*7 for _ in range(5-n)]
    symmetric=all(a[i][j]==a[j][i] for i in range(n) for j in range(n))
    path4=n==4 and sorted(sum(row) for row in a)==[1,1,2,2] and symmetric
    s='size' if n==5 else 'relation' if not symmetric else 'motif' if path4 else 'train'
    return f'g{n}:{ident}',y,x,s
def set_reference(r):
    v=r['v'];n=r['n'];require(len(v)==n and all(len(row)==3 and all(i in (0,1) for i in row) for row in v),'set item dimensions')
    members=[{i for i in range(n) if v[i][j]} for j in range(3)];a,b,c=members
    y=[int(bool(a.intersection(b))),int(a.issubset(c)),int(len(b)>len(c)),int(len(a.symmetric_difference(c))%2==0)]
    keys=sorted(row[0]+2*row[1]+4*row[2] for row in v)
    x=[row+[1,0,0,0] for row in v]+[[0]*7 for _ in range(5-n)]
    return f's{n}:'+''.join(map(str,keys)),y,x,'size' if n==5 else 'motif' if 0 in keys and 7 in keys else 'train'
def feature_keys(x):
    values=np.asarray(np.round(x*4),dtype=np.int64)
    require(np.max(np.abs(values-x*4))<1e-10 and values.min()>=0 and values.max()<=4,'feature encoding out of range')
    return np.sort(values@np.array([5**i for i in range(7)],dtype=np.int64),axis=-1)
def logits(x,p,arch,domain):
    # Reference forward uses explicit per-position affine functions rather than trainer pooling path.
    if arch=='invariant':
        mi=1 if domain=='graph' else 3
        hidden=np.zeros((len(x),len(p['b'])))
        for j in range(5):hidden+=np.tanh(np.einsum('bi,ih->bh',x[:,j,:],p['w'])+p['b'])*x[:,j,mi,None]
    else:hidden=np.tanh(np.einsum('bi,ih->bh',x.reshape(len(x),35),p['w'])+p['b'])
    return np.einsum('bh,hc->bc',hidden,p['v'])+p['c']
def expected(x,y,p,arch,domain,obj):
    z=logits(x,p,arch,domain);z-=z.max(1,keepdims=True);q=np.exp(z);q/=q.sum(1,keepdims=True)
    total=np.zeros(len(y))
    for k in range(16):
        d=1/(1+np.exp(-p['decoder'][k]))
        c=np.where(y==1,d,1-d);r=c.prod(1) if obj=='sparse_exact' else c.mean(1)
        total+=q[:,k]*r
    return float(total.mean())
def ref_metrics(y,p):
    correct=(y==p);ba=[]
    for j in range(4):
        labels=collections.Counter(y[:,j].tolist())
        ba.append(sum(sum(int(p[i,j]==y[i,j]) for i in range(len(y)) if y[i,j]==k)/labels[k] for k in (0,1))/2 if len(labels)==2 else None)
    return {'n':len(y),'exact':float(sum(all(row) for row in correct)/len(y)),'bit_accuracy':float(correct.sum()/correct.size),'balanced_by_predicate':ba,'balanced_mean':float(np.mean([b for b in ba if b is not None])) if any(b is not None for b in ba) else None,'prevalence':y.mean(0).tolist()}
def compare(got,want):
    if isinstance(want,dict):
        require(set(got)==set(want),'metric keys')
        for k in want:compare(got[k],want[k])
    elif isinstance(want,list):
        require(len(got)==len(want),'metric list')
        for a,b in zip(got,want):compare(a,b)
    elif want is None:require(got is None,'undefined metric')
    else:require(abs(got-want)<1e-10,'metric mismatch')
def main():
    out=pathlib.Path(sys.argv[1]);conf=pathlib.Path(sys.argv[2]);cfg=read(conf);data=read(out/'dataset.json');cases=read(out/'cases.json');summary=read(out/'summary.json')
    require(sha(conf)==summary['config_sha256'] and sha(out/'dataset.json')==summary['dataset_sha256'] and sha(out/'cases.json')==summary['cases_sha256'],'top-level hash')
    canonical=0;metricchecks=0;train_events=0;frozen=0;grads=0;maxerr=0.;domain_data={}
    for domain,rows in data.items():
        seen=set()
        for r in rows:
            ident,y,x,s=(graph_reference(r) if domain=='graph' else set_reference(r))
            require(ident==r['id'] and ident not in seen and y==r['y'] and x==r['x'] and s==r['split'],'independent identity/labels/features/split')
            seen.add(ident);canonical+=1
        domain_data[domain]=(np.array([r['x'] for r in rows]),np.array([r['y'] for r in rows]),np.array([r['n'] for r in rows]),np.array([r['split'] for r in rows]))
    expected_keys=set(it.product(cfg['domains'],cfg['architecture'],cfg['schedule'],cfg['objective'],cfg['seeds']))
    require(len(cases)==len(expected_keys) and {(c['domain'],c['architecture'],c['schedule'],c['objective'],c['seed']) for c in cases}==expected_keys,'case coverage')
    for c in cases:
        domain,arch,sched,obj,seed=[c[k] for k in ['domain','architecture','schedule','objective','seed']]
        key=f'{domain}_{arch}_{sched}_{obj}_{seed}';x,y,n,splits=domain_data[domain];train=np.flatnonzero(splits=='train')
        for file,digest in c['files'].items():require(sha(out/file)==digest,'file hash')
        p={k:np.array(v) for k,v in read(out/(key+'_model.json')).items()};dec=(p['decoder']>=0).astype(int);require(sum(v.size for v in p.values())==c['params'],'parameter count')
        trmsg=logits(x[train],p,arch,domain).argmax(1);const=np.bincount(trmsg,minlength=16).argmax()
        trainlabels=y[train]@np.array([8,4,2,1]);most=np.bincount(trainlabels,minlength=16).argmax();mode=np.array([(most>>i)&1 for i in [3,2,1,0]])
        with np.load(out/(key+'_tape.npz'),allow_pickle=False) as t:
            ids=t['ids'];xx=t['x'];require(ids.shape==(cfg['steps'],cfg['batch']) and xx.shape==(*ids.shape,5,7),'training tape shape')
            require(np.all(splits[ids]=='train'),'training test leakage')
            if sched=='curriculum':require(np.all(n[ids[:cfg['steps']//2]]==3),'curriculum leakage')
            require(np.array_equal(feature_keys(xx),feature_keys(x[ids])),'training permutation/feature mismatch')
            require(np.array_equal(t['first_x'],xx[0]) and np.array_equal(t['first_y'],y[ids[0]]) and np.allclose(t['curve'],c['curve']),'first batch and curve')
            init={k:t['init_'+k].copy() for k in p};gx=t['first_x'];gy=t['first_y']
            require(abs(expected(gx,gy,init,arch,domain,obj)-c['curve'][0])<1e-11,'first objective')
            for k,v in init.items():
                for j in (0,v.size//2,v.size-1):
                    q=v.flat[j];v.flat[j]=q+1e-5;up=expected(gx,gy,init,arch,domain,obj);v.flat[j]=q-1e-5;dn=expected(gx,gy,init,arch,domain,obj);v.flat[j]=q
                    err=abs((up-dn)/2e-5-t['grad_'+k].flat[j]);maxerr=max(maxerr,float(err));require(err<1e-7,'gradient finite difference');grads+=1
            train_events+=ids.size
        ev=read(out/(key+'_eval.json'))
        for s,e in ev.items():
            ids=np.array(e['ids']);require(np.array_equal(ids,np.flatnonzero(splits==s)),'eval membership')
            xx=x[ids];yy=y[ids];rel=np.array(e['relabel_x']);require(np.array_equal(feature_keys(xx),feature_keys(rel)),'relabel mismatch')
            m=logits(xx,p,arch,domain).argmax(1);m2=logits(rel,p,arch,domain).argmax(1)
            require(np.array_equal(m,e['message']) and np.array_equal(m2,e['relabel_message']),'frozen sender')
            require(np.array_equal(dec[m],e['prediction']) and np.array_equal(dec[m2],e['relabel_prediction']),'frozen receiver')
            if arch=='invariant':require(np.array_equal(m,m2),'invariant relabel violation')
            random=np.array(e['random_message']);require(np.all((random>=0)&(random<16)) and np.all(np.array(e['constant_message'])==const) and np.array_equal(e['trainmode'],mode),'control wire')
            ref={'normal':ref_metrics(yy,dec[m]),'relabel':ref_metrics(yy,dec[m2]),'random_message':ref_metrics(yy,dec[random]),'constant_message':ref_metrics(yy,np.broadcast_to(dec[const],yy.shape)),'no_channel_trainmode':ref_metrics(yy,np.broadcast_to(mode,yy.shape))}
            for k,v in ref.items():compare(c['metrics'][s][k],v);metricchecks+=1
            mm=c['metrics'][s];require(mm['fixed_wire_bits']==4,'bit accounting')
            require(abs(mm['message_relabel_agreement']-(m==m2).mean())<1e-10 and abs(mm['prediction_relabel_agreement']-(dec[m]==dec[m2]).all(1).mean())<1e-10,'permutation metrics')
            probs=np.bincount(m,minlength=16)/len(m);h=-sum(v*np.log2(v) for v in probs if v>0)
            require(abs(h-mm['message_entropy_bits'])<1e-10,'entropy');oracle=np.bincount(yy@np.array([8,4,2,1]),minlength=16).max()/len(yy);require(abs(oracle-mm['no_channel_test_oracle_exact'])<1e-10,'no channel oracle')
            frozen+=2*len(ids)
    result={'result':'PASS','canonical_records':canonical,'cases':len(cases),'training_feature_events_audited':train_events,'frozen_eval_replays':frozen,'metric_groups_checked':metricchecks,'finite_difference_checks':grads,'max_gradient_error':maxerr,'scope':'independent semantic/feature/split/metric/frozen model reference; first-step numerical gradients; not full independent optimizer trajectory or external replication'}
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print('M3_VERIFY '+json.dumps(result,separators=(',',':')),flush=True)
if __name__=='__main__':main()
