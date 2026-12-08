"""Fixed six-bit graph-to-query channel; separate Alpha and Beta parameters."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import itertools,json,numpy as np,torch as t
from pathlib import Path
R=Path(__file__).parent;t.set_num_threads(1);t.use_deterministic_algorithms(True);E=t.nn.functional.one_hot
edges=list(itertools.permutations(range(4),2));edges=np.array(edges);X=np.array(list(itertools.product(range(2),repeat=12)),dtype=np.int64);seeds=list(range(2201,2209));N=len(seeds);B=96;steps=800
# All 4 possible active triples; training excludes graphs containing either directed triangle.
valid=[];motif=[];easy=[]
for nodes in itertools.combinations(range(4),3):
 mask=np.isin(edges[:,0],nodes)&np.isin(edges[:,1],nodes); ids=np.flatnonzero(mask);gx=np.flatnonzero((X[:,~mask]==0).all(1));cy=np.zeros(len(gx),bool)
 for a,b,c in [nodes,(nodes[0],nodes[2],nodes[1])]:
  ei=[np.flatnonzero((edges==e).all(1))[0] for e in [(a,b),(b,c),(c,a)]];cy|=(X[gx][:,ei]==1).all(1)
 for g,m in zip(gx,cy):
  for q in ids:
   (motif if m else valid).append((g,q))
   if not m and X[g].sum()<=2:easy.append((g,q))
valid=np.unique(valid,axis=0);motif=np.unique(motif,axis=0);easy=np.unique(easy,axis=0)
# Remove every training pair from motif evaluation (same graph can have padding ambiguity).
assert not set(map(tuple,valid))&set(map(tuple,motif))
# Strict four-node evaluation: every node participates in at least one edge.
active=np.stack([(X[:,(edges==j).any(1)]!=0).any(1) for j in range(4)],1).all(1);four=np.array(list(itertools.product(np.flatnonzero(active),range(12))))

def init(dims,offset):
 p=[]
 for j,(i,o) in enumerate(zip(dims[:-1],dims[1:])):
  w=[];b=[]
  for s in seeds:
   g=t.Generator().manual_seed(s+offset+100000*j);w.append((t.rand(i,o,generator=g)*2-1)/i**.5);b.append((t.rand(1,o,generator=g)*2-1)/i**.5)
  p.extend([t.stack(w).requires_grad_(),t.stack(b).requires_grad_()])
 return p

def net(x,p):return (x.bmm(p[0])+p[1]).tanh().bmm(p[2])+p[3]
def sample(z,gs):
 p=z.softmax(-1);lp=z.log_softmax(-1);a=t.stack([t.multinomial(q.reshape(-1,q.shape[-1]),1,generator=g).reshape(q.shape[:-1]) for q,g in zip(p.detach(),gs)]);return a,lp.gather(-1,a[...,None]).squeeze(-1),-(p*lp).sum(-1)
def run(mode,curriculum):
 tag=f'graph_{mode}_{curriculum}';pa=init([12,48,12],1000);pb=init([24,48,2],2000);opt=t.optim.Adam(pa+pb,lr=.008);rs=[np.random.default_rng(s+10000) for s in seeds];ga=[t.Generator().manual_seed(s+20000) for s in seeds];gb=[t.Generator().manual_seed(s+30000) for s in seeds];events=[];xt=t.tensor(X).float()
 for step in range(steps):
  pool=easy if curriculum=='curriculum' and step<steps//2 else valid
  pools=[pool[X[pool[:,0],pool[:,1]]==j] for j in range(2)]
  ex=np.stack([r.permutation(np.concatenate([p[r.integers(len(p),size=B//2)] for p in pools])) for r in rs]);gi,qi=ex.transpose(2,0,1);y=t.tensor(X[gi,qi]);v=E(t.tensor(qi),12).float();z=net(xt[gi],pa).reshape(N,B,3,4)
  if mode=='reward':
   a,la,ea=sample(z,ga);pred,lb,eb=sample(net(t.cat([v,E(a,4).float().flatten(-2)],-1),pb),gb);r=(pred==y).float();adv=r-r.mean(1,keepdim=True);loss=-(adv*(la.sum(-1)+lb)).mean(1)-.01*(ea.sum(-1)+eb).mean(1)
  else:
   soft=z.softmax(-1);a=soft.argmax(-1);wire=(E(a,4).float()+soft-soft.detach()).flatten(-2);p=net(t.cat([v,wire],-1),pb);pred=p.detach().argmax(-1);loss=t.nn.functional.cross_entropy(p.reshape(-1,2),y.reshape(-1)).reshape(1)*N
  opt.zero_grad();loss.sum().backward();opt.step();events.append(np.concatenate([ex,a.numpy(),pred.numpy()[...,None]],-1).astype('uint16'))
 with t.no_grad():
  messages=net(xt.expand(N,-1,-1),pa).reshape(N,-1,3,4).argmax(-1).numpy();predictions={};rows=[]
  for label,pool in [('train',valid),('motif',motif),('four',four)]:
   preds=[];ab=[]
   for e in np.array_split(pool,max(1,len(pool)//1024)):
    gi,qi=e.T;v=E(t.tensor(qi),12).float().expand(N,-1,-1);wire=E(t.tensor(messages[:,gi]),4).float().flatten(-2);preds.append(net(t.cat([v,wire],-1),pb).argmax(-1).numpy());ab.append(net(t.cat([v,E(t.zeros_like(t.tensor(messages[:,gi])),4).float().flatten(-2)],-1),pb).argmax(-1).numpy())
   pred=np.concatenate(preds,1);ab=np.concatenate(ab,1);y=X[pool[:,0],pool[:,1]];predictions[label+'_pred']=pred;predictions[label+'_ablation']=ab
   for i,s in enumerate(seeds):
    bal=lambda p:float(np.mean([(p[y==j]==j).mean() for j in [0,1]]));rows.append(dict(seed=s,split=label,balanced=bal(pred[i]),ablation=bal(ab[i]),accuracy=float((pred[i]==y).mean())))
 np.savez_compressed(R/'logs'/f'{tag}.npz',states=X,edges=edges,valid=valid,motif=motif,four=four,easy=easy,seeds=seeds,messages=messages,events=np.stack(events),**predictions);np.savez_compressed(R/'models'/f'{tag}.npz',**{f'{k}{j}':v.detach().numpy() for k,ps in [('a',pa),('b',pb)] for j,v in enumerate(ps)});(R/'results'/f'{tag}.json').write_text(json.dumps(rows,indent=2));print(tag,{s:float(np.mean([r['balanced'] for r in rows if r['split']==s])) for s in ['train','motif','four']},flush=True)
if __name__=='__main__':
 for mode in ('reward','ste'):
  for curriculum in ('uniform','curriculum'):run(mode,curriculum)
