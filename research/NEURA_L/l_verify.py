"""Independent local NumPy/SciPy replay; no trainer imports or PyTorch."""
import itertools,json,math,numpy as np
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
R=Path(__file__).parent;checks={};fails=[]
def check(ok,category,detail):
 checks[category]=checks.get(category,0)+1
 if not bool(ok):fails.append(f'{category}: {detail}')
def read(name):return json.loads((R/'results'/f'{name}.json').read_text())
def load(name):return np.load(R/'logs'/f'{name}.npz',allow_pickle=False),np.load(R/'models'/f'{name}.npz',allow_pickle=False)
def net(x,p):return np.tanh(x@p[0]+p[1])@p[2]+p[3]
def sm(z):
 z=z-z.max(-1,keepdims=True);a=np.exp(z);return a/a.sum(-1,keepdims=True)
def get(m,k,i,n=4):return [m[f'{k}{j}'][i] for j in range(n)]
def entropy(x):
 n=np.unique(x,axis=0,return_counts=True)[1]/len(x);return float(-(n*np.log2(n)).sum())
def replay_dialogue():
 results={}; X=np.array(list(itertools.product(range(4),repeat=3)));obs=np.eye(4,dtype=np.float32)[X].reshape(64,12);tr=X.sum(1)%4!=0
 for f in sorted((R/'models').glob('dialogue_*.npz')):
  tag=f.stem;d,m=load(tag);rr=read(tag);paths=d['paths'];Q=int(paths[:,0].max()+1);A=int(paths[:,1].max()+1);P=len(paths);two=paths.shape[1]==4;output=[]
  check(np.array_equal(d['states'],X) and np.array_equal(d['train'],tr),'dialogue',tag+' data');check(np.max(abs(d['path_prob'].sum(-1)-1))<2e-6,'dialogue',tag+' path sums')
  if 'events' in d and d['events'].size:check(d['events'].shape==(600,12,48,3,2) and d['events'][...,0].max()<P and d['events'][...,1].max()<4,'dialogue',tag+' sampled event range')
  for i,s in enumerate(d['seeds']):
   pa=get(m,'p',i);b=sm(m['p4'][i]);q=m['fixed_query'][i] if 'fixed_query' in m else sm(m['query'][i]);a=sm(net(np.concatenate([np.repeat(obs,Q,0),np.tile(np.eye(Q,dtype=np.float32),(64,1))],1),pa)).reshape(64,Q,A)
   pp=np.empty((64,3,P));p2=None
   if two:
    q2=sm(m['p6'][i]);pa2=[m[f'p{j}'][i] for j in range(7,11)];hist=list(itertools.product(range(Q),range(A),range(Q)));h=np.array([np.concatenate([np.eye(Q)[x],np.eye(A)[y],np.eye(Q)[z]]) for x,y,z in hist],dtype=np.float32);p2=sm(net(np.concatenate([np.repeat(obs,len(hist),0),np.tile(h,(64,1))],1),pa2)).reshape(64,Q,A,Q,A)
   for k,path in enumerate(paths):
    u,v=path[:2];pp[:,:,k]=a[:,u,v,None]*q[None,:,u]
    if two:w,z=path[2:];pp[:,:,k]*=p2[:,u,v,w,z,None]*q2[None,:,u,v,w]
   check(np.allclose(pp,d['path_prob'][i],atol=2e-6),'dialogue',f'{tag} {s} path model');check(np.allclose(b,d['receiver_prob'][i],atol=2e-6),'dialogue',f'{tag} {s} receiver model')
   # Explicit agent-local greedy communication, no path marginal trick.
   choose=np.zeros((64,3),int);prediction=np.zeros((64,3),int);forced=np.empty((Q,64,3),int);random_expected=[]
   for state,j in itertools.product(range(64),range(3)):
    def message(u):
     v=int(a[state,u].argmax());path=(u,v)
     if two:w=int(q2[j,u,v].argmax());z=int(p2[state,u,v,w].argmax());path+=(w,z)
     k=np.flatnonzero((paths==path).all(1))[0];return k,int(b[j,k].argmax())
    u=int(q[j].argmax());choose[state,j],prediction[state,j]=message(u)
    for qu in range(Q):forced[qu,state,j]=message(qu)[1]
   check(np.array_equal(choose,d['selected'][i]),'dialogue',f'{tag} {s} path selection');check(np.array_equal(prediction,d['pred'][i]),'dialogue',f'{tag} {s} predictions');fit=prediction==X
   expected=sum(pp[:,:,k]*np.stack([b[j,k,X[:,j]] for j in range(3)],1) for k in range(P));row=rr[i];check(abs(fit[~tr].mean()-row['test'])<1e-12 and abs(fit[tr].mean()-row['train'])<1e-12,'dialogue',f'{tag} {s} metrics');check(abs(expected[~tr].mean()-row['expected_test'])<2e-6,'dialogue',f'{tag} {s} expected metric')
   swapped=np.stack([forced[q[(j+1)%3].argmax(),:,j] for j in range(3)],1);output.append(dict(seed=int(s),actual=float(fit[~tr].mean()),constant=float((forced[0,~tr]==X[~tr]).mean()),swapped=float((swapped[~tr]==X[~tr]).mean()),q_distinct=len(set(q.argmax(-1))),forced=[float((p[~tr]==X[~tr]).mean()) for p in forced]))
  results[tag]=output
 return results

def replay_graph():
 results={}
 for f in sorted((R/'models').glob('graph_*.npz')):
  tag=f.stem;d,m=load(tag);rr=read(tag);X=d['states'];edges=d['edges'];ev=d['events'];valid=d['valid'];motif=d['motif'];four=d['four'];easy=d['easy'];validids=set((valid[:,0]*12+valid[:,1]).tolist());easyids=set((easy[:,0]*12+easy[:,1]).tolist());ids=ev[...,0].astype(int)*12+ev[...,1]
  check(not validids&set((motif[:,0]*12+motif[:,1]).tolist()),'graph',tag+' split disjoint');check(set(np.unique(ids))<=validids,'graph',tag+' no holdout training');check((X[ev[...,0],ev[...,1]].sum(-1)==48).all(),'graph',tag+' balanced samples');check((ev[...,2:5]<4).all() and (ev[...,5]<2).all(),'graph',tag+' message range');
  if tag.endswith('curriculum'):check(set(np.unique(ids[:400]))<=easyids,'graph',tag+' curriculum');
  # Independent permutation index, maps directed edges and state IDs.
  perms=list(itertools.permutations(range(4)));edge_map={tuple(e):k for k,e in enumerate(edges)};powers=2**np.arange(11,-1,-1);mapping=[]
  for perm in perms:
   idx=np.array([edge_map[(perm[a],perm[b])] for a,b in edges]);rev=np.argsort(idx);mapping.append((X[:,rev]@powers,idx))
  out=[]
  for i,s in enumerate(d['seeds']):
   a=net(X.astype('f'),get(m,'a',i)).reshape(-1,3,4).argmax(-1);check(np.array_equal(a,d['messages'][i]),'graph',f'{tag} {s} sender');bpar=get(m,'b',i);table=net(np.concatenate([np.repeat(np.eye(12,dtype='f'),64,0),np.tile(np.eye(4,dtype='f')[np.array(list(itertools.product(range(4),repeat=3)))].reshape(64,12),(12,1))],1),bpar).argmax(-1).reshape(12,64);mid=a@np.array([16,4,1]);allpred=table[:,mid].T
   for name,pool in [('train',valid),('motif',motif),('four',four)]:
    g,q=pool.T;p=allpred[g,q];abl=table[q,0];y=X[g,q];bal=lambda x:float(np.mean([(x[y==j]==j).mean() for j in [0,1]]));row=next(r for r in rr if r['seed']==s and r['split']==name);check(np.array_equal(p,d[name+'_pred'][i]) and np.array_equal(abl,d[name+'_ablation'][i]),'graph',f'{tag} {s} {name} receiver');check(abs(bal(p)-row['balanced'])<1e-12 and abs(bal(abl)-row['ablation'])<1e-12,'graph',f'{tag} {s} {name} metrics')
   g,q=four.T;p=allpred[g,q];consistent=[float((p==allpred[gm[g],qm[q]]).mean()) for gm,qm in mapping];out.append(dict(seed=int(s),permutation_consistency=float(np.mean(consistent[1:])),identity=consistent[0]));check(consistent[0]==1,'graph',f'{tag} {s} identity permutation')
  results[tag]=out
 return results

def replay_noise():
 result={}
 for f in sorted((R/'models').glob('noise_*.npz')):
  tag=f.stem;d,m=load(tag);rr=read(tag);X=d['states'];tr=d['train'];obs=np.eye(4,dtype='f')[X].reshape(64,12);out=[]
  for i,s in enumerate(d['seeds']):
   a=net(obs,get(m,'a',i)).reshape(64,3,4).argmax(-1);b=net(obs,get(m,'b',i)).reshape(64,3,4).argmax(-1);check(np.array_equal(a,d['messages'][i]) and np.array_equal(b,d['decoder'][i]),'noise',f'{tag} {s} model replay');mid=a@np.array([16,4,1]);h=entropy(a);d1=(X[:,None]!=X[None,:]).sum(-1);d2=(a[:,None]!=a[None,:]).sum(-1);iu=np.triu_indices(64,1);rho=float(spearmanr(d1[iu],d2[iu]).statistic) if np.ptp(d2[iu]) else None;out.append(dict(seed=int(s),entropy=h,mutual_information=h,topographic_similarity=rho))
   for r in [r for r in rr if r['seed']==s]:
    p=r['eval_noise'];scores=np.zeros(64);fields=np.zeros(64);total=0.
    for mask in range(64):
     n=mask.bit_count();w=p**n*(1-p)**(6-n);total+=w;fit=b[mid^mask]==X;scores+=w*fit.all(1);fields+=w*fit.mean(1)
    check(abs(total-1)<1e-12,'noise',f'{tag} {s} {p} probability');check(abs(scores[~tr].mean()-r['test'])<3e-7 and abs(scores[tr].mean()-r['train'])<3e-7 and abs(fields[~tr].mean()-r['test_field'])<3e-7 and abs(h-r['entropy'])<1e-12,'noise',f'{tag} {s} {p} metrics')
  result[tag]=out
 return result

def replay_alignment():
 d=np.load(R/'logs/alignment_codes.npz');rr=read('alignment');ll=json.loads((R/'logs/alignment_trials.json').read_text());check(len(rr)==len(ll),'alignment','row count');slots=list(itertools.permutations(range(3)))
 for n,(r,l) in enumerate(zip(rr,ll)):
  src=d['sources'][r['source']][l['shuffled_order']];dst=d['targets'][r['target']];a=np.array(l['anchor']);h=np.array(l['held']);p=r['slot_order'];m=np.array(r['symbol_maps']);check(len(a)==r['anchors'] and len(set(a)&set(h))==0 and set(a)|set(h)==set(range(64)),'alignment',f'{n} split');pr=np.stack([m[j,src[:,k]] for j,k in enumerate(p)],1);check(np.array_equal(pr,l['prediction']) and abs((pr[h]==dst[h]).all(1).mean()-r['aligned'])<1e-12,'alignment',f'{n} prediction');
  # Independent assignment optimum for every slot permutation; no anchor leakage.
  mat=np.zeros((3,3),int)
  for j,k in itertools.product(range(3),repeat=2):
   c=np.zeros((4,4),int);np.add.at(c,(src[a,k],dst[a,j]),1);u,v=linear_sum_assignment(c,maximize=True);mat[j,k]=c[u,v].sum()
  opt=max(sum(mat[j,k] for j,k in enumerate(p2)) for p2 in slots);check((pr[a]==dst[a]).sum()==opt,'alignment',f'{n} optimum')
 return len(rr)
if __name__=='__main__':
 out=dict(dialogue=replay_dialogue(),graph=replay_graph(),noise=replay_noise(),alignment_trials=replay_alignment(),checks=checks,failures=fails);(R/'results/verification.json').write_text(json.dumps(out,indent=2));print(checks,'total',sum(checks.values()),'failures',len(fails));print(fails[:30]);assert not fails
