"""Independent NumPy replay of saved models, plus nested archive, split and channel checks.
Same host; not independent organizational certification. No imports from trainers."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,json,itertools,hashlib,zipfile,io,sys
from collections import Counter
R=Path(__file__).parent;checks=Counter();errors=[];exact_noise=[]
def check(cond,where):
 checks[where]+=1
 if not bool(cond):errors.append(where)
def equal(a,b,where):check(np.array_equal(a,b),where)
def net(x,p):return np.tanh(x@p[0]+p[1])@p[2]+p[3]
def params(m,pre):return [m[pre+str(i)] for i in range(4)]
def dec(z,fields):return np.stack([a.argmax(-1) for a in np.split(z,np.cumsum(fields)[:-1],axis=-1)],-1)
def entropy(m):
 c=np.unique(m,axis=0,return_counts=True)[1]/len(m);return float(-(c*np.log2(c)).sum())
def hist(z,prefix):
 lines=z.read(prefix+'SHA256SUMS').decode().splitlines();check(z.testzip() is None,'historical_zip_crc')
 for l in lines:
  h,p=l.split(maxsplit=1);p=p.lstrip('*');check(hashlib.sha256(z.read(prefix+p)).hexdigest()==h,'historical_manifest')
def history(parent):
 with zipfile.ZipFile(parent) as z:
  hist(z,'NEURA_J/');old=z.read('history/NEURA_Research_Package_v1.0.zip');c=json.loads(z.read('NEURA_J/checkpoint.json'));check(hashlib.sha256(old).hexdigest()==c['parent_sha256'],'historical_parent_hash')
  with zipfile.ZipFile(io.BytesIO(old)) as q:hist(q,'NEURA_v1.0/')
def graph():
 for tag in ['graph_cost0','graph_cost3']:
  rows=json.loads((R/'results'/f'{tag}.json').read_text());raw=np.load(R/'logs'/f'{tag}_train.npz')['events'];
  for phase in ['base','adapt']:
   d=np.load(R/'logs'/f'{tag}_{phase}.npz');m=np.load(R/'models'/f'{tag}_{phase}.npz');X=d['state'];obs=d['observations'];n=len(d['seeds']);cycle=((X[:,3]*X[:,6]*X[:,7]+X[:,4]*X[:,5]*X[:,8])>0);novel=(X[:,:3]==2).any(1);base=~cycle&~novel;equal(base,d['base'],'graph_split');equal(cycle,d['cycle'],'graph_split');equal(novel,d['novel'],'graph_split')
   for i in range(n):
    p=[m['a'+str(j)][i] for j in range(6)];h=np.tanh(obs@p[0]+p[1]);active=np.ones(len(X),bool);msg=[];length=np.zeros(len(X),int)
    for _ in range(6):
     a=np.where(active,(h@p[4]+p[5]).argmax(-1),8);length+=active;active&=a!=8;msg.append(a);h=np.tanh(np.concatenate([h,np.eye(9,dtype='f')[a]],-1)@p[2]+p[3])
    msg=np.stack(msg,-1);pred=dec(net(np.eye(9,dtype='f')[msg].reshape(len(X),-1),[p[i] for p in params(m,'b')]),[3]*3+[2]*6);equal(msg,d['message'][i],'graph_message_replay');equal(pred,d['prediction'][i],'graph_prediction_replay');equal(length,d['length'][i],'graph_eos_cost')
    few=np.isin(np.arange(len(X)),d['few'][i]);check((few&~(novel&~cycle)).sum()==0 and few.sum()==24,'graph_fewshot_disjoint');ids=raw[:800,i,:,0] if phase=='base' else raw[800:,i,:,0];check(np.all((base if phase=='base' else base|few)[ids]),'graph_train_no_leakage');z=raw[:800,i,:,1:7] if phase=='base' else raw[800:,i,:,1:7];check(np.all((z[...,1:]!=8)<= (z[...,:-1]!=8)),'graph_eos_padding')
    row=next(r for r in rows if r['phase']==phase and r['seed']==int(d['seeds'][i]));check(abs(entropy(msg)-row['message_entropy'])<1e-8,'graph_entropy');
    for k,mask in {'base':base,'cycle':cycle&~novel,'new_atom':novel&~cycle&~few,'new_atom_cycle':novel&cycle,'fewshot':few}.items():check(abs((pred[mask]==X[mask]).all(1).mean()-row[k])<1e-12,'graph_metric');check(abs((pred[mask]==X[mask]).mean()-row[k+'_field'])<1e-12,'graph_metric')
def channels():
 for tag in ['graph_ste','categorical_noise0','categorical_noise5','latent_noise0','latent_noise5']:
  d=np.load(R/'logs'/f'{tag}.npz');m=np.load(R/'models'/f'{tag}.npz');rows=json.loads((R/'results'/f'{tag}.json').read_text());X=d['state'];obs=d['observations'];graph=tag=='graph_ste';latent=tag.startswith('latent');K,L=(8,6) if graph else (4,3);levels=np.linspace(-1,1,K,dtype='f');fields=[3]*3+[2]*6 if graph else [4]*3;n=len(d['seeds']);raw=d['events'];
  for phase in ['base','adapt'] if graph else ['base']:
   for i in range(n):
    pa=[a[i] for a in params(m,phase+'_a')];pb=[a[i] for a in params(m,phase+'_b')];z=net(obs,pa);ids=np.rint((np.tanh(z)+1)*(K-1)/2).astype(int).clip(0,K-1) if latent else z.reshape(len(X),L,K).argmax(-1)
    if graph:
     few=np.isin(np.arange(len(X)),d['few'][i]);cycle=d['cycle'];novel=d['novel'];ms={'base':d['train'][i],'cycle':cycle&~novel,'new_atom':novel&~cycle&~few,'new_atom_cycle':novel&cycle};ix=raw[:1000,i,:,0] if phase=='base' else raw[1000:,i,:,0];check(np.all((ms['base'] if phase=='base' else ms['base']|few)[ix]),'ste_graph_no_leakage')
    else:
     ms={'train':d['train'][i],'test':~d['train'][i]};check(np.all(ms['train'][raw[:,i,:,0]]),'channel_train_no_leakage')
    for prob in [0.] if graph else [0.,.01,.05,.1,.2]:
     pre=f'{phase}_{int(prob*100)}';sent=d[pre+'_message'][i];rx=d[pre+'_received'][i];pred0=d[pre+'_prediction'][i];equal(np.broadcast_to(ids,sent.shape),sent,'channel_message_replay');check(np.all((rx>=0)&(rx<K)),'channel_alphabet');
     if prob==0:equal(sent,rx,'channel_clean')
     v=levels[rx] if latent else np.eye(K,dtype='f')[rx].reshape(*rx.shape[:-1],L*K);pred=dec(net(v,pb),fields);equal(pred,pred0,'channel_prediction_replay');row=next(r for r in rows if r['phase']==phase and r['seed']==int(d['seeds'][i]) and r['eval_noise']==prob)
     for key,mask in ms.items():check(abs((pred[:,mask]==X[None,mask]).all(-1).mean()-row[key])<1e-12,'channel_accuracy');check(abs((pred[:,mask]==X[None,mask]).mean()-row[key+'_field'])<1e-12,'channel_accuracy')
     check(abs(entropy(ids)-row['entropy'])<1e-8,'channel_entropy')
    if not graph:
     # enumerate all 64 possible BSC error words, exact expectation on each uniform heldout state
     flips=np.array(list(itertools.product(range(4),repeat=3)));weight=np.array([sum(int(x).bit_count() for x in f) for f in flips]);rx=ids[None]^flips[:,None];v=levels[rx] if latent else np.eye(K,dtype='f')[rx].reshape(64,64,12);pred=dec(net(v,pb),fields);correct=(pred[:,ms['test']]==X[None,ms['test']]).all(-1).mean(-1)
     for prob in [0.,.01,.05,.1,.2]:exact_noise.append(dict(condition=tag,seed=int(d['seeds'][i]),noise=prob,exact_test=float((correct*prob**weight*(1-prob)**(6-weight)).sum())))
  if tag.endswith('noise0') or graph:equal(raw[...,1:1+L],raw[...,1+L:1+2*L],'training_clean_channel')
def population():
 for tag,gens in [('population',4),('turnover',3)]:
  d=np.load(R/'logs'/f'{tag}.npz');m=np.load(R/'models'/f'{tag}.npz');rows=json.loads((R/'results'/f'{tag}.json').read_text());meta=json.loads((R/'results'/f'{tag}_design.json').read_text());X=d['state'];orig=d['original'];parent=orig;obs=np.eye(4,dtype='f')[X].reshape(64,12)
  for i in range(0,len(orig),2):check(len(np.unique(orig[i],axis=0))==len(np.unique(orig[i+1],axis=0))==64 and {tuple(x) for x in orig[i]}=={tuple(x) for x in orig[i+1]},'matched_source_capacity')
  for g in range(1,gens+1):
   pre=f'g{g}_';teach=d[pre+('teach' if tag=='population' else 'train')];child=d[pre+'child'];n=len(orig)
   for i in range(0,n,2):equal(teach[i],teach[i+1],'paired_teaching_split')
   for i in range(n):
    pa=[a[i] for a in params(m,pre+'a')];pb=[a[i] for a in params(m,pre+'b')];cm=net(obs,pa).reshape(64,3,4).argmax(-1);equal(cm,child[i],'population_sender_replay');held=~np.isin(np.arange(64),teach[i]);r=next(r for r in rows if r['generation']==g and r['seed']==meta[i]['seed'] and r['arm']==meta[i]['arm']);
    for label,mm in [('self',cm),('parent',parent[i]),('original',orig[i])]:
     pred=net(np.eye(4,dtype='f')[mm].reshape(64,12),pb).reshape(64,3,4).argmax(-1);equal(pred,d[pre+label+'_prediction'][i],'population_receiver_replay');check(abs((pred[held]==X[held]).all(1).mean()-r[label+'_held'])<1e-12,'population_metric')
    if tag=='population':equal(parent[i,teach[i]],d[pre+'teacher_message'][i],'population_teaching_channel')
    else:
     ev=d[pre+'events'][:,i];check(np.all(np.isin(ev[...,0],teach[i])),'turnover_train_no_leakage');equal(parent[i,ev[:450,:,0]],ev[:450,:,1:4],'turnover_parent_channel');pred=net(np.eye(4,dtype='f')[ev[450:,:,1:4]].reshape(450,64,12),pb).reshape(450,64,3,4).argmax(-1);equal(pred,ev[450:,:,4:7],'turnover_frozen_receiver')
   parent=child
if __name__=='__main__':
 history(Path(sys.argv[1]) if len(sys.argv)>1 else R.parent/'NEURA_Research_Package_v1.1.zip');graph();channels();population();result=dict(checks=dict(checks),total=sum(checks.values()),failures=errors);(R/'results/verification.json').write_text(json.dumps(result,indent=2));(R/'results/exact_noise.json').write_text(json.dumps(exact_noise,indent=2));print(json.dumps(result,indent=2));assert not errors
