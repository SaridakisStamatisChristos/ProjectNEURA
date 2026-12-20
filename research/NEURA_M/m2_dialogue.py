"""M2 sampled reward-only dialogue with spawn-isolated Alpha/Beta and exact model control."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import gzip, hashlib, itertools, json, math, multiprocessing as mp, pathlib, platform, subprocess, sys, time
import numpy as np

STATES=np.array(list(itertools.product(range(4),repeat=3)),dtype=np.int64)
FEATURES=np.concatenate([np.eye(4,dtype=np.float64)[STATES].reshape(64,12),np.ones((64,1))],axis=1)
ADAPTIVE={'fixed_questions','random_questions','frozen_questions','learned_questions','exact_expectation'}
WIRE_COLUMNS=['state','query','sent_qtoken','received_qtoken','sent_a1_or_message','received_a1_or_message','continue','sent_a2','received_a2','guess','reward','forward_bits','reverse_bits']
MISSING=255

def sha(b):return hashlib.sha256(b).hexdigest()
def check(ok,msg):
    if not ok:raise ValueError(msg)
def ints(v,n,lo,hi):
    check(isinstance(v,list) and len(v)==n and all(type(x) is int and lo<=x<=hi for x in v),'invalid wire vector')
    return np.array(v,dtype=np.int64)
def ones(n):return np.ones((n,1),dtype=np.float64)

class Policy:
    def __init__(self,contexts,dim,actions,rng,lr,std):
        self.w=rng.normal(0,std,(contexts,dim,actions));self.m=np.zeros_like(self.w);self.v=np.zeros_like(self.w);self.t=0;self.lr=lr
    def probs(self,ctx,x):
        z=np.einsum('bi,bia->ba',x,self.w[ctx]);z-=z.max(1,keepdims=True)
        a=np.exp(z);return a/a.sum(1,keepdims=True)
    def accumulate(self,g,ctx,x,p,action,weight):
        if len(ctx)==0:return
        z=-p.copy();z[np.arange(len(ctx)),action]+=1;z*=weight[:,None]
        np.add.at(g,ctx,x[:,:,None]*z[:,None,:])
    def step(self,g):
        check(np.isfinite(g).all(),'nonfinite gradient')
        self.t+=1;self.m=.9*self.m+.1*g;self.v=.999*self.v+.001*g*g
        self.w+=self.lr*(self.m/(1-.9**self.t))/(np.sqrt(self.v/(1-.999**self.t))+1e-8)
        check(np.isfinite(self.w).all(),'nonfinite weight')

class Actor:
    def __init__(self,role,arm,seed,lr,std):
        self.role=role;self.arm=arm;self.rng=np.random.default_rng(seed)
        self.p={};self.n=0;self.training=False;self.memory=[]
        def add(k,c,d,a):self.p[k]=Policy(c,d,a,self.rng,lr,std)
        if role=='alpha':
            if arm=='one_way32':add('send',1,13,32)
            elif arm=='direction_dummy4':add('send',1,13,4)
            elif arm in ADAPTIVE:add('a1',3,13,2);add('a2',6,13,2)
        else:
            if arm in ADAPTIVE:
                add('question',3,1,4);add('cont',18,1,2);add('guess',57,1,4)
            else:
                size={'one_way32':32,'direction_dummy4':4,'no_channel':1}[arm];add('guess',3*size,1,4)
    def act(self,name,ctx,x,ids,learn=True):
        if len(ids)==0:return np.empty(0,dtype=np.int64)
        p=self.p[name].probs(ctx,x)
        if self.training:
            a=np.minimum((self.rng.random(len(ids))[:,None]>np.cumsum(p,axis=1)).sum(1),p.shape[1]-1)
        else:a=p.argmax(1)
        if self.training and learn:self.memory.append((name,ctx.copy(),x.copy(),p.copy(),a.copy(),ids.copy()))
        return a
    def snapshot(self):
        return {'role':self.role,'arm':self.arm,'pid':os.getpid(),'weights':{k:v.w.tolist() for k,v in self.p.items()}}
    def dispatch(self,cmd,payload):
        check(isinstance(payload,dict),'payload is not dict')
        if cmd=='start':
            key='x' if self.role=='alpha' else 'q'
            check(set(payload)=={key,'train'} and type(payload['train']) is bool,'private start schema')
            n=len(payload[key]);check(0<n<=4096,'batch size')
            obs=ints(payload[key],n,0,63 if self.role=='alpha' else 2)
            self.n=n;self.training=payload['train'];self.memory=[]
            if self.role=='alpha':self.x=FEATURES[obs].copy()
            else:self.q=obs
            return {'ok':True}
        if cmd=='snapshot':
            check(not payload,'snapshot schema');return self.snapshot()
        if cmd=='reward':
            check(set(payload)=={'reward'} and self.training,'reward schema')
            r=ints(payload['reward'],self.n,0,1).astype(float);adv=r-r.mean()
            grads={k:np.zeros_like(p.w) for k,p in self.p.items()};used=set()
            for k,c,x,p,a,ids in self.memory:
                self.p[k].accumulate(grads[k],c,x,p,a,adv[ids]/self.n);used.add(k)
            for k in sorted(used):self.p[k].step(grads[k])
            self.memory=[];return {'ok':True}
        ids=np.arange(self.n)
        if self.role=='alpha':
            if cmd=='oneway':
                check(self.arm in {'one_way32','direction_dummy4'},'oneway schema')
                if self.arm=='direction_dummy4':
                    check(set(payload)=={'dummy'} and np.all(ints(payload['dummy'],self.n,0,7)==0),'fixed reverse dummy schema')
                else:check(not payload,'oneway payload')
                return self.act('send',np.zeros(self.n,dtype=int),self.x,ids).tolist()
            if cmd=='first':
                check(set(payload)=={'qtoken'} and self.arm in ADAPTIVE,'first schema')
                self.tokens=ints(payload['qtoken'],self.n,0,3);use=np.flatnonzero(self.tokens!=3)
                self.a1=np.full(self.n,-1,dtype=int)
                self.a1[use]=self.act('a1',self.tokens[use],self.x[use],use)
                return self.a1.tolist()
            if cmd=='second':
                check(set(payload)=={'continue'} and self.arm in ADAPTIVE,'second schema')
                cont=ints(payload['continue'],self.n,-1,1)
                check(np.array_equal(cont==-1,self.tokens==3),'continuation mask')
                use=np.flatnonzero(cont==1);a=np.full(self.n,-1,dtype=int)
                a[use]=self.act('a2',2*self.tokens[use]+self.a1[use],self.x[use],use)
                return a.tolist()
        else:
            if cmd=='dummy':
                check(not payload and self.arm=='direction_dummy4','dummy schema');return [0]*self.n
            if cmd=='question':
                check(not payload and self.arm in ADAPTIVE,'question schema')
                if self.arm=='fixed_questions':self.tokens=self.q.copy()
                elif self.arm=='random_questions':self.tokens=self.rng.integers(0,4,self.n)
                else:self.tokens=self.act('question',self.q,ones(self.n),ids,learn=self.arm!='frozen_questions')
                return self.tokens.tolist()
            if cmd=='first':
                check(set(payload)=={'a1'} and self.arm in ADAPTIVE,'first receive schema')
                self.a1=ints(payload['a1'],self.n,-1,1)
                check(np.array_equal(self.a1==-1,self.tokens==3),'answer mask')
                use=np.flatnonzero(self.tokens!=3);self.cont=np.full(self.n,-1,dtype=int)
                ctx=6*self.q[use]+2*self.tokens[use]+self.a1[use]
                self.cont[use]=self.act('cont',ctx,ones(len(use)),use)
                return self.cont.tolist()
            if cmd=='final':
                check(set(payload)=={'a2'} and self.arm in ADAPTIVE,'final receive schema')
                a2=ints(payload['a2'],self.n,-1,1)
                check(np.array_equal(a2>=0,self.cont==1),'second answer mask')
                transcript=np.zeros(self.n,dtype=int)
                stop=np.flatnonzero(self.cont==0);go=np.flatnonzero(self.cont==1)
                transcript[stop]=1+2*self.tokens[stop]+self.a1[stop]
                transcript[go]=7+4*self.tokens[go]+2*self.a1[go]+a2[go]
                return self.act('guess',19*self.q+transcript,ones(self.n),ids).tolist()
            if cmd=='decode':
                check(set(payload)=={'message'} and self.arm in {'one_way32','direction_dummy4','no_channel'},'decode schema')
                size={'one_way32':32,'direction_dummy4':4,'no_channel':1}[self.arm]
                msg=ints(payload['message'],self.n,0,size-1)
                return self.act('guess',size*self.q+msg,ones(self.n),ids).tolist()
        raise ValueError('unsupported role/command '+self.role+'/'+cmd)

def worker(conn,role,arm,seed,lr,std):
    try:
        actor=Actor(role,arm,seed,lr,std)
        while True:
            cmd,p=conn.recv()
            if cmd=='shutdown':conn.send(('ok',True));return
            try:conn.send(('ok',actor.dispatch(cmd,p)))
            except (ValueError,TypeError,KeyError,AttributeError) as e:conn.send(('error',type(e).__name__+': '+str(e)))
    except EOFError:return
    finally:conn.close()

class Remote:
    def __init__(self,role,arm,seed,lr,std):
        ctx=mp.get_context('spawn');self.conn,child=ctx.Pipe();self.process=ctx.Process(target=worker,args=(child,role,arm,seed,lr,std))
        self.process.start();child.close()
    def call(self,cmd,**payload):
        self.conn.send((cmd,payload))
        if not self.conn.poll(30):raise TimeoutError('worker response deadline')
        status,result=self.conn.recv()
        if status!='ok':raise ValueError('worker rejected payload: '+str(result))
        return result
    def close(self):
        try:
            if self.process.is_alive():self.call('shutdown')
        finally:
            self.conn.close();self.process.join(3)
            if self.process.is_alive():self.process.terminate();self.process.join(3)
            if self.process.exitcode!=0:raise RuntimeError('worker exit '+str(self.process.exitcode))

class Local:
    def __init__(self,actor):self.actor=actor
    def call(self,cmd,**payload):return self.actor.dispatch(cmd,payload)

def interact(alpha,beta,arm,x,q,train,intervention='normal'):
    n=len(x);alpha.call('start',x=x.tolist(),train=train);beta.call('start',q=q.tolist(),train=train)
    missing=np.full(n,-1,dtype=int);qt=missing.copy();rq=missing.copy();a1=missing.copy();r1=missing.copy();cont=missing.copy();a2=missing.copy();r2=missing.copy();forward=np.zeros(n,dtype=int);reverse=forward.copy()
    if arm in ADAPTIVE:
        qt=np.array(beta.call('question'));rq=qt.copy()
        if intervention=='query_cyclic_corruption':rq=np.where(qt==3,3,(qt+1)%3)
        a1=np.array(alpha.call('first',qtoken=rq.tolist()));r1=a1.copy()
        if intervention=='constant_forward_answer':r1=np.where(a1<0,-1,0)
        cont=np.array(beta.call('first',a1=r1.tolist()))
        a2=np.array(alpha.call('second',**{'continue':cont.tolist()}));r2=a2.copy()
        if intervention=='constant_forward_answer':r2=np.where(a2<0,-1,0)
        y=np.array(beta.call('final',a2=r2.tolist()));forward=(qt!=3).astype(int)+(cont==1);reverse=2+(qt!=3).astype(int)
    elif arm in {'one_way32','direction_dummy4'}:
        if arm=='direction_dummy4':
            qt=np.array(beta.call('dummy'));rq=qt.copy();a1=np.array(alpha.call('oneway',dummy=rq.tolist()))
        else:a1=np.array(alpha.call('oneway'))
        r1=a1.copy()
        if intervention=='constant_forward_answer':r1[:]=0
        y=np.array(beta.call('decode',message=r1.tolist()));forward[:]=5 if arm=='one_way32' else 2
        if arm=='direction_dummy4':reverse[:]=3;qt[:]=0;rq[:]=0
    else:y=np.array(beta.call('decode',message=[0]*n))
    reward=(STATES[x,q]==y).astype(int)
    if train:
        alpha.call('reward',reward=reward.tolist());beta.call('reward',reward=reward.tolist())
    e=np.column_stack([x,q,qt,rq,a1,r1,cont,a2,r2,y,reward,forward,reverse]).astype(np.uint8)
    check(np.all(forward+reverse<=5),'wire budget exceeded')
    return e

def exact_train(alpha,beta,x,q,steps,out):
    """Centralized exact marginalization; target used only in joint model objective."""
    a=alpha.p;b=beta.p;f=FEATURES[x];n=len(x);one=ones(n);target=STATES[x,q]
    path_tape=[];correct_tape=[];curves=[];initial={f'initial_{role}_{k}':v.w.copy() for role,pol in [('alpha',a),('beta',b)] for k,v in pol.items()};first_grad={}
    for step in range(steps):
        ga={k:np.zeros_like(p.w) for k,p in a.items()};gb={k:np.zeros_like(p.w) for k,p in b.items()}
        pq=b['question'].probs(q,one);masses=[];pcorrect=[];total=np.zeros(n)
        def contribution(mass,trans,actions):
            cy=19*q+trans;py=b['guess'].probs(cy,one);correct=py[np.arange(n),target];weight=mass*correct/n
            b['guess'].accumulate(gb['guess'],cy,one,py,target,weight)
            for policies,grad,key,ctx,features,probs,action in actions:
                policies[key].accumulate(grad[key],ctx,features,probs,np.full(n,action,dtype=int),weight)
            total[:]+=mass*correct;masses.append(mass);pcorrect.append(correct)
        for token in range(4):
            qmass=pq[:,token];actions=[(b,gb,'question',q,one,pq,token)]
            if token==3:
                contribution(qmass,0,actions);continue
            ca=np.full(n,token,dtype=int);p1=a['a1'].probs(ca,f)
            for first in range(2):
                m1=qmass*p1[:,first];ac=actions+[(a,ga,'a1',ca,f,p1,first)]
                cc=6*q+2*token+first;pc=b['cont'].probs(cc,one)
                for cont in range(2):
                    m2=m1*pc[:,cont];ac2=ac+[(b,gb,'cont',cc,one,pc,cont)]
                    if cont==0:contribution(m2,1+2*token+first,ac2);continue
                    c2=np.full(n,2*token+first,dtype=int);p2=a['a2'].probs(c2,f)
                    for second in range(2):
                        contribution(m2*p2[:,second],7+4*token+2*first+second,ac2+[(a,ga,'a2',c2,f,p2,second)])
        mass=np.stack(masses,axis=1);correct=np.stack(pcorrect,axis=1)
        check(mass.shape==(n,19) and np.allclose(mass.sum(1),1,atol=1e-12),'exact path mass')
        check(np.allclose((mass*correct).sum(1),total),'exact expectation')
        path_tape.append(mass);correct_tape.append(correct);curves.append(float(total.mean()))
        if step==0:first_grad={**{f'grad_alpha_{k}':v.copy() for k,v in ga.items()},**{f'grad_beta_{k}':v.copy() for k,v in gb.items()}}
        for k in a:a[k].step(ga[k])
        for k in b:b[k].step(gb[k])
    np.savez_compressed(out,mass=np.stack(path_tape),correct=np.stack(correct_tape),expected=np.array(curves),x=x,q=q,**initial,**first_grad)
    return curves

def metrics(events,split):
    result={}
    for name,ids in [('train',split['train']),('test',split['test']),('full',list(range(64)))]:
        rows=events[np.isin(events[:,0],ids)]
        result[name]={'accuracy':float(rows[:,10].mean()),'forward_bits':float(rows[:,11].mean()),'reverse_bits':float(rows[:,12].mean()),'mean_total_bits':float((rows[:,11]+rows[:,12]).mean()),'episodes':len(rows)}
    return result

def run_case(arm,geometry,seed,split,cfg,out):
    start=time.monotonic();ts=cfg['training'];base=seed+(10000 if geometry=='pair_equality' else 0);key=f'{geometry}_{arm}_{seed}'
    rng=np.random.default_rng(base+300000);xall=np.repeat(np.arange(64),3);qall=np.tile(np.arange(3),64)
    lr=ts['learning_rate'];std=ts['init_std'];steps=ts['steps'];batch=ts['batch']
    a_seed=base+100000;b_seed=base+200000
    training_file=out/(key+('.npz' if arm=='exact_expectation' else '.bin.gz'));sampled=arm!='exact_expectation'
    check(set(split['train']).isdisjoint(split['test']) and len(split['train'])==48 and len(split['test'])==16,'locked split')
    if sampled:
        alpha=Remote('alpha',arm,a_seed,lr,std);beta=Remote('beta',arm,b_seed,lr,std)
        try:
            # Explicitly attack interface with a peer-private field; worker must reject.
            for obj,bad in [(alpha,{'x':[0],'q':[0],'train':True}),(beta,{'q':[0],'x':[0],'train':True})]:
                try:obj.call('start',**bad)
                except ValueError:pass
                else:raise ValueError('peer state injection accepted')
            raw=bytearray();curve=[]
            for _ in range(steps):
                x=rng.choice(split['train'],size=batch);q=rng.integers(0,3,batch)
                e=interact(alpha,beta,arm,x,q,True);raw.extend(e.tobytes());curve.append(float(e[:,10].mean()))
            training_file.write_bytes(gzip.compress(bytes(raw),mtime=0));raw_hash=sha(raw)
            before={'alpha':alpha.call('snapshot'),'beta':beta.call('snapshot')}
            ev={i:interact(alpha,beta,arm,xall,qall,False,i) for i in cfg['evaluation']['interventions']+['normal']}
            after={'alpha':alpha.call('snapshot'),'beta':beta.call('snapshot')}
            check(before==after,'evaluation changed weights')
            check(before['alpha']['pid']!=before['beta']['pid'],'not separate processes')
        finally:
            try:alpha.close()
            finally:beta.close()
    else:
        aa=Actor('alpha',arm,a_seed,lr,std);bb=Actor('beta',arm,b_seed,lr,std);x=np.repeat(np.array(split['train']),3);q=np.tile(np.arange(3),48)
        curve=exact_train(aa,bb,x,q,steps,training_file);raw_hash=None
        alpha=Local(aa);beta=Local(bb);before={'alpha':alpha.call('snapshot'),'beta':beta.call('snapshot')}
        ev={i:interact(alpha,beta,arm,xall,qall,False,i) for i in cfg['evaluation']['interventions']+['normal']}
        check(before=={'alpha':alpha.call('snapshot'),'beta':beta.call('snapshot')},'exact eval changed weights')
    model=out/(key+'_model.json');model.write_text(json.dumps(before,separators=(',',':'))+'\n')
    evalfile=out/(key+'_eval.json');evalfile.write_text(json.dumps({k:v.tolist() for k,v in ev.items()},separators=(',',':'))+'\n')
    case={'arm':arm,'geometry':geometry,'seed':seed,'alpha_seed':a_seed,'beta_seed':b_seed,'environment_seed':base+300000,'steps':steps,'batch':batch,
          'sampled':sampled,'strict_local_reward_only':sampled,'process_ids':[before['alpha']['pid'],before['beta']['pid']],
          'train_cases':steps*batch,'exact_path_count':0 if sampled else 19*steps*144,'training_file':training_file.name,'training_sha256':sha(training_file.read_bytes()),'raw_wire_sha256':raw_hash,
          'model_file':model.name,'model_sha256':sha(model.read_bytes()),'eval_file':evalfile.name,'eval_sha256':sha(evalfile.read_bytes()),'curve':curve,
          'metrics':{k:metrics(v,split) for k,v in ev.items()},'eval_events':{k:v.tolist() for k,v in ev.items()},
          'interface_attack':'PASS' if sampled else 'N/A centralized','frozen_eval':'PASS','seconds':time.monotonic()-start}
    print('M2_CASE '+json.dumps(case,separators=(',',':')),flush=True)
    return case

def main():
    config=pathlib.Path(sys.argv[1]);cfg=json.loads(config.read_text());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False)
    cases=[];start=time.monotonic()
    for geometry,split in cfg['splits'].items():
        for arm in cfg['arms']:
            for seed in cfg['seeds']:
                cases.append(run_case(arm,geometry,seed,split,cfg,out))
    (out/'cases.json').write_text(json.dumps(cases,separators=(',',':'))+'\n')
    summary={}
    for geometry in cfg['splits']:
        summary[geometry]={}
        for arm in cfg['arms']:
            subset=[c for c in cases if c['geometry']==geometry and c['arm']==arm]
            summary[geometry][arm]={i:{k:sum(c['metrics'][i]['test'][k] for c in subset)/len(subset) for k in ('accuracy','forward_bits','reverse_bits','mean_total_bits')} for i in ('normal','query_cyclic_corruption','constant_forward_answer')}
    result={'gate':'M2','phase':cfg['phase'],'cases':len(cases),'sampled_cases':sum(c['sampled'] for c in cases),'sampled_exposures':sum(c['train_cases'] for c in cases if c['sampled']),'exact_case_exposures':sum(c['train_cases'] for c in cases if not c['sampled']),'exact_path_count':sum(c['exact_path_count'] for c in cases),
            'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'config_sha256':sha(config.read_bytes()),'source_sha256':sha(pathlib.Path(__file__).read_bytes()),'cases_sha256':sha((out/'cases.json').read_bytes()),'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'duration_seconds':time.monotonic()-start,
            'wire_columns':WIRE_COLUMNS,'summary':summary,'limitations':['Process boundary is not security sandbox; trusted worker code, shared OS/filesystem/timing; no peer-private data in interface','Factorized Alpha features and tabular Beta architecture supplied; no language grammar claim','Equal maximum total bits, not equal realized bits; one-way and dialogue directional allocations differ','Exact marginalization is centralized model-assisted, unequal path compute','Random question control samples at evaluation; other policies greedy']}
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print('M2_SUMMARY '+json.dumps(result,separators=(',',':')),flush=True)

if __name__=='__main__':main()
