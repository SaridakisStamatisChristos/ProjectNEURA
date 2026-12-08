"""Statistical summary, exact-noise expectations, structural metrics, cross-play and inference ablations."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,json,itertools
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).parent

def load(name):return json.loads((R/'results'/f'{name}.json').read_text())
def save(name,v):(R/'results'/f'{name}.json').write_text(json.dumps(v,indent=2,allow_nan=False))
def means(rows,keys):return {k:float(np.mean([r[k] for r in rows])) for k in keys}
def ent(x):
 _,c=np.unique(x,axis=0,return_counts=True);p=c/len(x);return float(-(p*np.log2(p)).sum())
def topo(x,m,seed):
 r=np.random.default_rng(seed);pairs=r.integers(len(x),size=(20000,2));pairs=pairs[pairs[:,0]!=pairs[:,1]];a,b=pairs.T;d=(x[a]!=x[b]).sum(1);v=(m[a]!=m[b]).sum(1);return None if np.ptp(v)==0 else float(spearmanr(d,v).statistic)
def net(x,p):return np.tanh(x@p[0]+p[1])@p[2]+p[3]
def dec(z,fields):return np.stack([a.argmax(-1) for a in np.split(z,np.cumsum(fields)[:-1],axis=-1)],-1)
def graph_analysis():
 rows=[];abl={}
 for tag in ['graph_cost0','graph_cost3','graph_ste']:
  for phase in ['base','adapt']:
   if tag=='graph_ste':
    d=np.load(R/'logs'/f'{tag}.npz');md=np.load(R/'models'/f'{tag}.npz');messages=d[f'{phase}_0_message'][:,0];pred=d[f'{phase}_0_prediction'][:,0];base=d['train'][0];K=8;L=6;prefix=phase+'_b';length=np.full(messages.shape[:2],6)
   else:
    d=np.load(R/'logs'/f'{tag}_{phase}.npz');md=np.load(R/'models'/f'{tag}_{phase}.npz');messages=d['message'];pred=d['prediction'];base=d['base'];K=9;L=6;prefix='b';length=d['length']
   X=d['state'];cycle=d['cycle'];novel=d['novel'];n=len(messages);a=[]
   for i,m in enumerate(messages):
    few=np.isin(np.arange(len(X)),d['few'][i]);masks={'base':base,'cycle':cycle&~novel,'new_atom':novel&~cycle&~few,'new_atom_cycle':novel&cycle};p=[md[prefix+str(j)][i] for j in range(4)];r=np.random.default_rng(55000+i);sh=m[r.permutation(len(m))];const=np.broadcast_to(m[0],m.shape);rand=r.integers(K,size=m.shape)
    if K==9:rand=np.where(np.maximum.accumulate(rand==8,axis=1),8,rand)
    pp=[dec(net(np.eye(K,dtype='f')[mm].reshape(len(X),L*K),p),[3]*3+[2]*6) for mm in [sh,const,rand]];a.append(np.stack([m,sh,const,rand],0));row=dict(condition=tag,phase=phase,seed=int(d['seeds'][i]),entropy=ent(m),mutual_information_deterministic=ent(m),topographic_similarity=topo(X,m,61000+i),mean_wire_bits=float(length[i].mean()*(3 if K==8 else 4)),unique=len(np.unique(m,axis=0)))
    for key,mask in masks.items():
     row[key]=float((pred[i,mask]==X[mask]).all(1).mean());row[key+'_field']=float((pred[i,mask]==X[mask]).mean())
     for label,pr in zip(['permuted','constant','random'],pp):row[key+'_'+label]=float((pr[mask]==X[mask]).all(1).mean())
    rows.append(row)
    abl[f'{tag}_{phase}_{i}_predictions']=np.stack(pp)
   abl[f'{tag}_{phase}_messages']=np.array(a)
 np.savez_compressed(R/'logs/graph_ablation.npz',**abl);save('graph_structure',rows);return rows

def cluster(rows,gen,metric):
 # source code is the unit of resampling; each arm includes paired replicate seeds
 sources=sorted({tuple(r['source']) for r in rows});d=[]
 for s in sources:
  a=[r[metric] for r in rows if tuple(r['source'])==s and r['generation']==gen and r['arm']=='learned'];b=[r[metric] for r in rows if tuple(r['source'])==s and r['generation']==gen and r['arm']=='shuffled'];d.append(float(np.mean(a)-np.mean(b)))
 r=np.random.default_rng(88771+gen);boot=np.array(d)[r.integers(len(d),size=(10000,len(d)))].mean(1);return dict(source_clusters=len(d),source_differences=d,mean_difference=float(np.mean(d)),descriptive_bootstrap_95=np.quantile(boot,[.025,.975]).tolist())
def population_analysis():
 result={}
 for tag,gens in [('population',4),('turnover',3)]:
  rows=load(tag);data=np.load(R/'logs'/f'{tag}.npz');md=np.load(R/'models'/f'{tag}.npz');meta=load(tag+'_design');X=data['state'];n=len(meta);cross=[];out={}
  for gen in range(1,gens+1):
   out[str(gen)]={arm:means([r for r in rows if r['generation']==gen and r['arm']==arm],['self_held','parent_held','original_held','retention','parent_agreement','unique']) for arm in ['learned','shuffled']};out[str(gen)]['clustered_self_difference']=cluster(rows,gen,'self_held');child=data[f'g{gen}_child'];pre=f'g{gen}_b';teach=data[f'g{gen}_'+('teach' if tag=='population' else 'train')];pred=np.empty((n,n,64,3),dtype='uint8');scores=np.zeros((n,n))
   for i in range(n):
    p=[md[pre+str(j)][i] for j in range(4)];q=net(np.eye(4,dtype='f')[child].reshape(n,64,12),p).reshape(n,64,3,4).argmax(-1);pred[i]=q;mask=~np.isin(np.arange(64),teach[i]);scores[i]=(q[:,mask]==X[mask]).all(-1).mean(-1)
   np.savez_compressed(R/'logs'/f'{tag}_crossplay_g{gen}.npz',prediction=pred,accuracy=scores)
   same=[];different=[];other=[]
   for i,j in itertools.product(range(n),repeat=2):
    if i==j or meta[i]['arm']!='learned' or meta[j]['arm']!='learned':continue
    (same if meta[i]['source']==meta[j]['source'] else different).append(scores[i,j])
   out[str(gen)]['crossplay_same_source']=float(np.mean(same)) if same else None;out[str(gen)]['crossplay_different_source']=float(np.mean(different))
  result[tag]=out
 save('population_analysis',result);return result

def noise_analysis():
 rows=load('exact_noise');out={}
 for tag in sorted({r['condition'] for r in rows}):
  raw=load(tag);out[tag]={}
  d=np.load(R/'logs'/f'{tag}.npz');X=d['state'];M=d['base_0_message'][:,0];tops=[topo(X,m,19000+i) for i,m in enumerate(M)];out[tag]['mean_topographic_similarity']=float(np.mean([v for v in tops if v is not None]));out[tag]['mean_entropy']=float(np.mean([ent(m) for m in M]));out[tag]['exact']={str(p):means([r for r in rows if r['condition']==tag and r['noise']==p],['exact_test'])['exact_test'] for p in [0.,.01,.05,.1,.2]};out[tag]['monte_carlo']={str(p):means([r for r in raw if r['eval_noise']==p],['test'])['test'] for p in [0.,.01,.05,.1,.2]}
 save('noise_analysis',out);return out

def main():
 graph=graph_analysis();pop=population_analysis();noise=noise_analysis();plt.style.use('default')
 fig,ax=plt.subplots(figsize=(8,4.8))
 for tag,style in [('population','-'),('turnover','--')]:
  for arm in ['learned','shuffled']:
   gens=list(pop[tag]);ax.plot([int(g) for g in gens],[pop[tag][g][arm]['self_held']*100 for g in gens],style,marker='o',label=f'{tag} / {arm}')
 ax.set(xlabel='Generation',ylabel='Exact held-out accuracy (%)',ylim=(0,105),xticks=[1,2,3,4]);ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(R/'figures/population.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,4.8))
 for tag,vals in noise.items():ax.plot([float(p)*100 for p in vals['exact']],[a*100 for a in vals['exact'].values()],marker='o',label=tag)
 ax.set(xlabel='Independent bit flip probability (%)',ylabel='Exact expected held-out accuracy (%)',ylim=(0,100));ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(R/'figures/noise.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,4.8));labels=['base','cycle','new_atom','new_atom_cycle'];x=np.arange(4);w=.25
 for i,tag in enumerate(['graph_cost0','graph_cost3','graph_ste']):
  r=[r for r in graph if r['condition']==tag and r['phase']=='adapt'];ax.bar(x+(i-1)*w,[np.mean([z[l] for z in r])*100 for l in labels],w,label=tag)
 ax.set(xticks=x,xticklabels=['Familiar','Three-cycle','New attribute','New + cycle'],ylabel='Exact reconstruction (%)',ylim=(0,105));ax.legend();fig.tight_layout();fig.savefig(R/'figures/graphs.png',dpi=180);plt.close(fig)
 summary={'graph':{tag:{phase:means([r for r in graph if r['condition']==tag and r['phase']==phase],['base','cycle','new_atom','new_atom_cycle','mean_wire_bits','entropy','base_permuted','base_constant','base_random']) for phase in ['base','adapt']} for tag in ['graph_cost0','graph_cost3','graph_ste']},'population':pop,'noise':noise,'verification':load('verification'),'matched':load('matched'),'free':load('free')};save('summary',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
