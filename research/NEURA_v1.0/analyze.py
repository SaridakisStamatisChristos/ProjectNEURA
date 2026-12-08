from pathlib import Path
from collections import Counter
import json,csv,itertools
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
R=Path(__file__).resolve().parent
rows=json.loads((R/'results/runs.json').read_text()); groups={};summary={}
for r in rows:groups.setdefault(r['name'],[]).append(r)
metrics=['train_accuracy','test_accuracy','full_accuracy','attribute_accuracy','entropy_bits','mi_bits','capacity_bits','topsim','semantic_consistency','information_efficiency','test_predicate_accuracy','fixed_baseline_full','fixed_baseline_test']
def stats(x):
 x=[v for v in x if v is not None];return dict(mean=float(np.mean(x)),sd=float(np.std(x,ddof=1)) if len(x)>1 else None,min=float(min(x)),max=float(max(x)),n=len(x)) if x else None
for name,rs in groups.items():
 s={k:stats([r[k] for r in rs]) for k in metrics};s['controls']={k:stats([np.mean([v['full'] for label,v in r['controls'].items() if label.startswith(k)]) for r in rs]) for k in ['random_','permutation_','noise_','no_communication','reverse']};
 if rs[0]['mode']!='float':s['controls']['substitution']=stats([r['controls']['substitution']['full'] for r in rs]);
 s['controls']['ablation_mean']=stats([np.mean([v['full'] for label,v in r['controls'].items() if label.startswith('ablate_')]) for r in rs]);
 if name=='C':s['gamma']={n:stats([r['gamma'][n]['test_accuracy'] for r in rs]) for n in ('12','24','48')}
 summary[name]=s
# Observer fits one-to-one positional lexicon exclusively on seen combinations. A slot mapping can fail.
obs=[]; specimens=[]
for r in groups.get('C',[]):
 seed=r['seed'];z=np.load(R/'logs'/f'C_{seed}_eval.npz');x,m,p,tr=(z[k] for k in ['state','message','prediction','train_mask']);train=x[tr];mt=m[tr]; scores=np.zeros((3,3));maps={}
 for j,k in itertools.product(range(3),repeat=2):
  dic={int(s):int(Counter(train[mt[:,j]==s,k]).most_common(1)[0][0]) for s in np.unique(mt[:,j])};maps[j,k]=dic;scores[j,k]=np.mean([dic[int(s)]==a for s,a in zip(mt[:,j],train[:,k])])
 j,k=linear_sum_assignment(-scores);lex=np.full(x.shape,-1);mapping=[]
 for jj,kk in zip(j,k):
  dic=maps[jj,kk];lex[:,kk]=[dic.get(int(s),-1) for s in m[:,jj]];mapping.append(dict(position=int(jj),attribute=int(kk),dictionary=dic,seen_slot_accuracy=float(scores[jj,kk]),test_slot_accuracy=float((lex[~tr,kk]==x[~tr,kk]).mean())))
 obs.append(dict(seed=seed,mapping=mapping,seen_exact=float(np.all(lex[tr]==x[tr],1).mean()),heldout_exact=float(np.all(lex[~tr]==x[~tr],1).mean())))
 for i in range(len(x)):
  specimens.append(dict(seed=seed,split='seen' if tr[i] else 'unseen',state=' '.join(map(str,x[i])),message=' '.join(f'S{v}' for v in m[i]),beta_translation=' '.join(map(str,p[i])),observer_translation=' '.join(map(str,lex[i])),exact=int(np.all(x[i]==p[i]))))
summary['C']['observer_heldout']=stats([v['heldout_exact'] for v in obs]);(R/'results/observer.json').write_text(json.dumps(obs,indent=2));(R/'results/summary.json').write_text(json.dumps(summary,indent=2));
with (R/'results/specimens.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=specimens[0].keys());w.writeheader();w.writerows(specimens)
with (R/'results/run_metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=['name','seed']+metrics);w.writeheader();w.writerows([{k:r[k] for k in w.fieldnames} for r in rows])
# Visualize empirical seed means, displaying SD (not CI).
fig,ax=plt.subplots(figsize=(11,5)); names=[n for n in groups if summary[n]['test_accuracy']];pos=np.arange(len(names));
for j,key in enumerate(['train_accuracy','test_accuracy']):ax.bar(pos+(j-.5)*.36,[summary[n][key]['mean'] for n in names],.36,yerr=[summary[n][key]['sd'] or 0 for n in names],label=key.replace('_',' '),capsize=3)
ax.set_xticks(pos,names,rotation=25);ax.set_ylim(0,1.12);ax.set_ylabel('Exact state reconstruction');ax.legend();ax.set_title('NEURA: familiar vs held-out combinations (mean ± seed SD)');fig.tight_layout();fig.savefig(R/'figures/generalization.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5));ns=['D1','D2','C','D4'];x=[summary[n]['capacity_bits']['mean'] for n in ns];
for key in ['train_accuracy','test_accuracy','full_accuracy','fixed_baseline_full']:ax.plot(x,[summary[n][key]['mean'] for n in ns],marker='o',label=key.replace('_',' '))
ax.set(xlabel='Nominal bits per message',ylabel='Exact accuracy',ylim=(0,1.05),title='Bandwidth sweep (independently retrained)');ax.legend();fig.tight_layout();fig.savefig(R/'figures/bandwidth.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5)); names=['full_accuracy','random_','permutation_','noise_','no_communication','reverse','substitution','ablation_mean']; vals=[summary['C']['full_accuracy']['mean']]+[summary['C']['controls'][n]['mean'] for n in names[1:]];ax.barh(names[::-1],vals[::-1]);ax.set(xlim=(0,1),xlabel='Exact accuracy (full grid)',title='Campaign C: intervention controls');fig.tight_layout();fig.savefig(R/'figures/interventions.png',dpi=180);plt.close(fig)
for name,s in summary.items():print(name, ' '.join(f'{k}={s[k]["mean"]:.3f}' for k in ['train_accuracy','test_accuracy','full_accuracy','entropy_bits','topsim'] if s[k]))
print('gamma',summary['C']['gamma']);print('observer',summary['C']['observer_heldout']);print('C controls',summary['C']['controls'])
