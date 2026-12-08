"""Post-discovery analyses: lexical decoding, cross-play, reward-only transmission and new tasks."""
from pathlib import Path
from collections import Counter
from itertools import permutations
import json,csv
import numpy as np
import torch
from torch import nn
from experiment import Beta,channel,pred,acc,ce
R=Path(__file__).resolve().parent
rows=json.loads((R/'results/runs.json').read_text());obs=[];specimens=[];transfer=[];crossplay=[];tasks=[]
def load(r):
 return np.load(R/'logs'/f"{r['name']}_{r['seed']}_eval.npz")
def fit_lexicon(x,m,tr):
 scores={};maps={}
 for j in range(3):
  for k in range(3):
   dic={int(s):int(Counter(x[tr & (m[:,j]==s),k]).most_common(1)[0][0]) for s in np.unique(m[tr,j])};maps[j,k]=dic;scores[j,k]=sum(dic[int(s)]==v for s,v in zip(m[tr,j],x[tr,k]))
 perm=max(permutations(range(3)),key=lambda p:sum(scores[j,k] for j,k in enumerate(p)));lex=np.full(x.shape,-1);mapping=[]
 for j,k in enumerate(perm):
  dic=maps[j,k];lex[:,k]=[dic.get(int(s),-1) for s in m[:,j]];mapping.append(dict(position=j,attribute=k,dictionary=dic,seen_slot_accuracy=float((lex[tr,k]==x[tr,k]).mean()),test_slot_accuracy=float((lex[~tr,k]==x[~tr,k]).mean())))
 return lex,mapping

def predicates(x):return np.stack([x[:,0]==x[:,1],(x.sum(1)%2)==0,x[:,0]<x[:,1]],1).astype('int64')
if __name__=='__main__':
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 for r in rows:
  if not (r['name'].startswith('C_reward') or r['name']=='C'):continue
  z=load(r);x,m,p,tr=[z[k] for k in ('state','message','prediction','train_mask')];lex,mapping=fit_lexicon(x,m,tr);perfect=bool(np.all(lex==x) and np.all(p==x) and all(len(q['dictionary'])==4 and len(set(q['dictionary'].values()))==4 for q in mapping))
  obs.append(dict(name=r['name'],seed=r['seed'],mapping=mapping,seen_exact=acc(x[tr],lex[tr]),heldout_exact=acc(x[~tr],lex[~tr]),full_exact=acc(x,lex),perfect_factorization=perfect))
  for i in range(len(x)):
   specimens.append(dict(name=r['name'],seed=r['seed'],split='seen' if tr[i] else 'unseen',state=' '.join(map(str,x[i])),message=' '.join(f'S{v}' for v in m[i]),beta_translation=' '.join(map(str,p[i])),observer_translation=' '.join(map(str,lex[i])),exact=int(np.all(x[i]==p[i]))))
  if r['name']!='C_reward':continue
  seed=r['seed'];rng=np.random.default_rng(seed+20000);order=rng.permutation(np.flatnonzero(tr))
  for n in (12,24,48):
   torch.manual_seed(seed+600+n);g=Beta(3,3,'reward');op=torch.optim.Adam(g.parameters(),lr=.008);idx=order[:n];y=torch.tensor(x[idx]);gm=channel(m[idx],'reward');acts=[];rewards=[]
   for step in range(500):
    out=g(gm);dist=torch.distributions.Categorical(logits=out);p=dist.sample();reward=(p==y).float().mean(1);adv=(reward-reward.mean()).detach();loss=-(adv*dist.log_prob(p).sum(1)).mean()-.02*dist.entropy().mean();op.zero_grad();loss.backward();op.step();acts.append(p.numpy());rewards.append(reward.numpy())
   gp=pred(g,m,'reward');key=f'Gamma_reward_{seed}_{n}';torch.save(g.state_dict(),R/'models'/f'{key}.pt');np.savez_compressed(R/'logs'/f'{key}.npz',subset=idx,state=x[idx],message=m[idx],actions=acts,rewards=rewards,eval_prediction=gp)
   transfer.append(dict(seed=seed,n=n,subset_accuracy=acc(x[idx],gp[idx]),train_accuracy=acc(x[tr],gp[tr]),test_accuracy=acc(x[~tr],gp[~tr]),full_accuracy=acc(x,gp)))
  # New direct task heads, not previously part of the Alpha/Beta learning objective.
  torch.manual_seed(seed+30000);net=nn.Sequential(nn.Linear(12,64),nn.Tanh(),nn.Linear(64,6));op=torch.optim.Adam(net.parameters(),lr=.008);y=predicates(x);gm=channel(m[tr],'reward');gy=torch.tensor(y[tr]);log=[]
  for step in range(300):
   out=net(gm).reshape(-1,3,2);loss=ce(out,gy);log.append(out.argmax(-1).detach().numpy());op.zero_grad();loss.backward();op.step()
  with torch.no_grad():q=net(channel(m,'reward')).reshape(-1,3,2).argmax(-1).numpy()
  majority=np.array([Counter(y[tr,j]).most_common(1)[0][0] for j in range(3)]);key=f'NovelTask_{seed}';torch.save(net.state_dict(),R/'models'/f'{key}.pt');np.savez_compressed(R/'logs'/f'{key}.npz',state=x,train_mask=tr,message=m,labels=y,train_predictions=log,eval_prediction=q,majority=majority)
  tasks.append(dict(seed=seed,test_accuracy=(q[~tr]==y[~tr]).mean(0).tolist(),majority_accuracy=(majority==y[~tr]).mean(0).tolist(),decoded_predicate_accuracy=(predicates(z['prediction'])[~tr]==y[~tr]).mean(0).tolist()))
  for other in [rr for rr in rows if rr['name']=='C_reward']:
   b=Beta(3,3,'reward');b.load_state_dict(torch.load(R/'models'/f"C_reward_{other['seed']}.pt",weights_only=True)['beta']);p2=pred(b,m,'reward');crossplay.append(dict(sender=seed,receiver=other['seed'],full_accuracy=acc(x,p2),test_accuracy=acc(x[~tr],p2[~tr]),predictions=p2.tolist()))
 (R/'results/extended.json').write_text(json.dumps(dict(observer=obs,reward_gamma=transfer,novel_tasks=tasks,crossplay=crossplay),indent=2));
 with (R/'results/all_specimens.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=specimens[0].keys());w.writeheader();w.writerows(specimens)
 print('Perfect factorizations',[(q['name'],q['seed']) for q in obs if q['perfect_factorization']]);print('Reward Gamma test means',{n:float(np.mean([q['test_accuracy'] for q in transfer if q['n']==n])) for n in (12,24,48)});print('Novel task means',np.mean([q['test_accuracy'] for q in tasks],0));print('Crossplay off-diagonal',np.mean([q['full_accuracy'] for q in crossplay if q['sender']!=q['receiver']]))
