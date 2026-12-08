"""Corpus structure diagnostics, using the full finite evaluation grid."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import numpy as np,json,math
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
R=Path(__file__).resolve().parent
rows=json.loads((R/'results/runs.json').read_text()); output={}; msg={}
def H(v):
 v=np.asarray(v).reshape(len(v),-1);p=np.array(list(Counter(map(tuple,v)).values()))/len(v);return float(-sum(p*np.log2(p)))
for r in rows:
 if r['mode']=='float':continue
 key=f"{r['name']}_{r['seed']}";z=np.load(R/'logs'/f'{key}_eval.npz');x,m,tr=z['state'],z['message'],z['train_mask'];d=r['d'];l=r['length'];msg.setdefault(r['name'],[]).append((r['seed'],m))
 output[key]={'unigram_counts':dict(sorted(Counter(map(str,m.flatten())).items())),'position_entropy':[H(m[:,j]) for j in range(l)],'total_correlation_bits':sum(H(m[:,j]) for j in range(l))-H(m),'adjacent_conditional_entropy':[H(m[:,j:j+2])-H(m[:,j]) for j in range(l-1)],'adjacent_bigrams':{f'{j}:{j+1}':{' '.join(map(str,k)):v for k,v in Counter(map(tuple,m[:,j:j+2])).items()} for j in range(l-1)},'predicate_majority_heldout':float(max(np.mean(x[~tr,0]==x[~tr,1]),np.mean(x[~tr,0]!=x[~tr,1]))) if d>1 and (~tr).any() else None}
convergence={}
for name,ms in msg.items():
 pairs=[]
 for (s,m),(t,n) in combinations(ms,2):
  a,b=pdist(m,'hamming'),pdist(n,'hamming');pairs.append(dict(seed_a=s,seed_b=t,raw_message_agreement=float(np.all(m==n,1).mean()),topology_correlation=float(spearmanr(a,b).statistic) if np.ptp(a) and np.ptp(b) else None))
 convergence[name]=pairs
(R/'results/structure.json').write_text(json.dumps(dict(corpus=output,cross_seed=convergence),indent=2,allow_nan=False))
