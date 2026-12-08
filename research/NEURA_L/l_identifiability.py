"""Exact stabilizer count for the slot-and-symbol permutation group on 4^3 states."""
import itertools,math,json,numpy as np
from collections import Counter
from pathlib import Path
R=Path(__file__).parent;X=np.array(list(itertools.product(range(4),repeat=3)));facts=np.array([math.factorial(i) for i in range(5)]);perms=list(itertools.permutations(range(3)));symbol=np.array(list(itertools.permutations(range(4))))
def stabilizer(a):
 # a: (batch,anchors,3); canonical equality pattern via pairwise equality.
 n=a.shape[1];r=np.stack([(a==v).any(1) for v in range(4)],1).sum(1);eq=np.stack([a[:,i]==a[:,j] for i,j in itertools.combinations(range(n),2)],1) if n>1 else np.zeros((len(a),0,3),bool);same=np.stack([(eq[:,:,i]==eq[:,:,j]).all(1) for i,j in [(0,1),(0,2),(1,2)]],1).sum(1);slot=np.where(same==3,6,np.where(same==1,2,1));return facts[4-r].prod(1)*slot

def run():
 results=[];rng=np.random.default_rng(2501)
 for n in range(1,5):
  it=itertools.combinations(range(64),n);hist=Counter()
  while True:
   ids=np.array(list(itertools.islice(it,8192)),int)
   if len(ids)==0:break
   v=stabilizer(X[ids]);hist.update(v.tolist())
  assert sum(hist.values())==math.comb(64,n);results.append(dict(anchors=n,mode='exhaustive',samples=sum(hist.values()),unique=hist[1],fraction=hist[1]/sum(hist.values()),histogram=dict(sorted(hist.items()))))
 for n in (5,6,8,12,16,24):
  ids=np.stack([rng.choice(64,n,replace=False) for _ in range(20000)]);v=stabilizer(X[ids]);hist=Counter(v.tolist());results.append(dict(anchors=n,mode='Monte Carlo',samples=len(v),unique=hist[1],fraction=hist[1]/len(v),histogram=dict(sorted(hist.items()))))
 # Verify count by direct enumeration of all 82,944 adapters for 30 anchor sets and explicit witness.
 maps=np.array(list(itertools.product(range(24),repeat=3)));tests=[];witness=np.array([[0,0,0],[0,1,1],[1,0,2],[2,2,2]]);cases=[witness]+[X[rng.choice(64,n,replace=False)] for n in (1,2,3,4,8,16) for _ in range(5)]
 for a in cases:
  count=0
  for p in perms:
   b=np.stack([symbol[maps[:,j,None],a[None,:,k]] for j,k in enumerate(p)],-1);count+=int((b==a).all((1,2)).sum())
  expected=int(stabilizer(a[None])[0]);assert count==expected;tests.append(dict(anchors=a.tolist(),direct=count,formula=expected))
 out=dict(group_size=6*24**3,results=results,verification=tests,minimum_unique_anchors=4,witness=witness.tolist());(R/'results/identifiability.json').write_text(json.dumps(out,indent=2));print([(r['anchors'],r['mode'],r['fraction']) for r in results],flush=True);print('direct enumeration checks',len(tests))
if __name__=='__main__':run()
