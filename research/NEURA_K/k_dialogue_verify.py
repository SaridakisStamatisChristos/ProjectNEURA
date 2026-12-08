"""Independent NumPy dialogue replay, channel ablation metrics and finite oracle bounds.
Oracle chooses arbitrary decoder triples and best sender message for each state; it is NOT a learned agent.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,json,itertools
R=Path(__file__).parent

def net(x,p):return np.tanh(x@p[0]+p[1])@p[2]+p[3]
def oracle(X,mask):
 # 4 messages, each decoded as three guesses depending on private query. Repeated guesses cannot improve maximum.
 X=X[mask];C=np.array(list(itertools.product(range(4),repeat=3)));match=(C[:,None,:]==X[None,:,:]).sum(-1).astype('uint8');best=-1;arg=None;counter=0
 it=itertools.combinations(range(64),4)
 while True:
  a=np.array(list(itertools.islice(it,8192)),dtype=int)
  if len(a)==0:break
  score=match[a].max(1).sum(1);i=score.argmax()
  if score[i]>best:best=int(score[i]);arg=a[i].tolist()
  counter+=len(a)
 return dict(exhaustive_codebooks=counter,states=len(X),optimal_correct=best,accuracy=best/(3*len(X)),decoder_guesses=C[arg].tolist())
def run():
 checks=0;failures=[];oracles={}
 def check(cond,label):
  nonlocal checks;checks+=1
  if not bool(cond):failures.append(label)
 for Q in (1,2,4):
  tag=f'dialogue_q{Q}';d=np.load(R/'logs'/f'{tag}.npz');md=np.load(R/'models'/f'{tag}.npz');rows=json.loads((R/'results'/f'{tag}.json').read_text());X=d['state'];tr=X.sum(1)%4!=0;check(np.array_equal(tr,d['train']),'split');obs=np.eye(4,dtype='f')[X].reshape(64,12);st=np.repeat(np.arange(64),3);query=np.tile(np.arange(3),64);v=np.eye(3,dtype='f')[query];target=X[st,query];ev=d['events'];check(np.all(tr[ev[...,0]]),'training_split');check(np.all((ev[...,2]>=0)&(ev[...,2]<Q)),'question_alphabet');check(np.all((ev[...,3:]>=0)&(ev[...,3:]<4)),'answer_prediction_range');check(np.all((ev[...,1]>=0)&(ev[...,1]<3)),'query_range');
  for i,s in enumerate(d['seeds']):
   pa=[md['a'+str(j)][i] for j in range(4)];pq=[md['q'+str(j)][i] for j in range(4)];pb=[md['b'+str(j)][i] for j in range(4)];q=net(v,pq).argmax(-1)
   for mode in ['actual','constant','swapped','random_answer']:
    qt=q if mode in ['actual','random_answer'] else np.zeros_like(q) if mode=='constant' else np.roll(q.reshape(64,3),1,-1).ravel();check(np.array_equal(qt,d[mode+'_question'][i]),'question_replay');a=net(np.concatenate([obs[st],np.eye(Q,dtype='f')[qt]],-1),pa).argmax(-1)
    if mode=='random_answer':a=np.random.default_rng(int(s)+50000).integers(4,size=len(st))
    p=net(np.concatenate([v,np.eye(4,dtype='f')[a]],-1),pb).argmax(-1);check(np.array_equal(a,d[mode+'_answer'][i]),'answer_replay');check(np.array_equal(p,d[mode+'_prediction'][i]),'receiver_replay');row=next(r for r in rows if r['seed']==s and r['mode']==mode);check(abs((p[~tr[st]]==target[~tr[st]]).mean()-row['test'])<1e-12,'test_metric');check(abs((p[tr[st]]==target[tr[st]]).mean()-row['train'])<1e-12,'train_metric')
   for qv in range(Q):
    a=net(np.concatenate([obs,np.eye(Q,dtype='f')[np.full(64,qv)]],-1),pa).argmax(-1);check(np.array_equal(a,d['answer_intervention'][i,qv]),'answer_intervention')
   for av in range(4):
    p=net(np.concatenate([np.eye(3,dtype='f'),np.eye(4,dtype='f')[np.full(3,av)]],-1),pb).argmax(-1);check(np.array_equal(p,d['receiver_intervention'][i,av]),'receiver_intervention')
  if Q==1:
   for k,m in [('full',np.ones(64,bool)),('train',tr),('test',~tr)]:oracles[k]=oracle(X,m)
 # Q=2: on every split each pair of attrs uniformly distributed, so max pair correct total 20/32, plus perfect singleton.
 check(all(np.ptp(np.unique(X[m][:,[i,j]],axis=0,return_counts=True)[1])==0 for m in [np.ones(64,bool),tr,~tr] for i,j in itertools.combinations(range(3),2)),'pair_uniformity')
 result=dict(checks=checks,failures=failures,one_way_oracles=oracles,two_question_upper_bound=.75,four_question_upper_bound=1.0,uniform_random_answer_expected=.25)
 (R/'results/dialogue_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));assert not failures
if __name__=='__main__':run()
