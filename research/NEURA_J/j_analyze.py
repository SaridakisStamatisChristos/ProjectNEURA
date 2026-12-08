from pathlib import Path
import json,numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest
R=Path(__file__).parent
load=lambda s:json.loads((R/'results'/f'{s}.json').read_text())
rng=np.random.default_rng(20261208);out={};contrasts={}
for f in sorted((R/'results').glob('*.json')):
 if f.stem.startswith(('verification','gamma','summary','environment')):continue
 rs=json.loads(f.read_text()); rs=[r for r in rs if r.get('step',900)==900];a=np.array([r['test'] for r in rs]);bs=a[rng.integers(len(a),size=(10000,len(a)))].mean(1);d=dict(n=len(a),mean_test=float(a.mean()),bootstrap95=np.quantile(bs,[.025,.975]).tolist(),mean_train=float(np.mean([r['train'] for r in rs])))
 if 'perfect' in rs[0]:
  k=sum(r['perfect'] for r in rs);ci=binomtest(k,len(rs)).proportion_ci(method='wilson');d.update(perfect=k,wilson95=[ci.low,ci.high])
 out[f.stem]=d
for k in ('modular','random','pair'):
 a=np.array([r['test'] for r in load(k+'_factor_shaped') if r['step']==900]);b=np.array([r['test'] for r in load(k+'_opaque_shaped') if r['step']==900]);d=a-b;contrasts[k]=dict(difference=float(d.mean()),bootstrap95=np.quantile(d[rng.integers(30,size=(10000,30))].mean(1),[.025,.975]).tolist())
g=load('gamma');gamma={}
for n in (12,24,48):
 gamma[str(n)]={str(k):float(np.mean([r['test'] for r in g if r['examples']==n and r['perfect']==k])) for k in (True,False)}
summary=dict(conditions=out,paired_factor_minus_opaque=contrasts,gamma=gamma,primary_trajectories=180,additional_reward_trajectories=60,numpy=30,isolated=5,controls=90,relational=20,gamma_trajectories=len(g),new_training_events=385*900*64+len(g)*600*32,new_verification_checks=5158+720,perfect_intervention_cases=86016);(R/'results/summary.json').write_text(json.dumps(summary,indent=2))
fig,ax=plt.subplots(figsize=(8,4.5));ks=['modular','random','pair'];p=np.arange(3)
for i,t in enumerate(('factor','opaque')):
 q=[out[f'{k}_{t}_shaped'] for k in ks];v=np.array([r['mean_test'] for r in q]);lo=np.array([r['bootstrap95'][0] for r in q]);hi=np.array([r['bootstrap95'][1] for r in q]);ax.bar(p+(i-.5)*.32,v,.32,yerr=[v-lo,hi-v],capsize=3,label=t)
ax.set_xticks(p,ks);ax.set_ylim(0,1);ax.set_ylabel('Held-out exact accuracy');ax.legend();ax.set_title('Campaign J1: structured vs opaque inputs (30 seeds/cell)');fig.tight_layout();fig.savefig(R/'figures/causal.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4.5));
for k in ('True','False'):ax.plot([12,24,48],[gamma[str(n)][k] for n in (12,24,48)],'o-',label='Perfect source code' if k=='True' else 'Matched nonperfect code')
ax.set_xticks([12,24,48]);ax.set_ylim(0,1.05);ax.set_xlabel('Distinct exposure states');ax.set_ylabel('Held-out exact accuracy');ax.legend();ax.set_title('Gamma: fresh linear reward-only learners');fig.tight_layout();fig.savefig(R/'figures/gamma.png',dpi=180);plt.close(fig)
print(json.dumps(summary,indent=2))
