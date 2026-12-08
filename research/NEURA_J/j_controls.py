"""Fresh receivers trained under fixed, random and constant channels; no sender gradients."""
from j_train import *
for mode in ('fixed','random','constant'):
 tr=X.sum(1)%4!=0; idx=np.flatnonzero(tr); pb=init([12,64,12],2000);opt=t.optim.Adam(pb,lr=.008);rng=[np.random.default_rng(s+30303) for s in seeds];ga=[t.Generator().manual_seed(s+22222) for s in seeds];mr=[np.random.default_rng(s+67890) for s in seeds];raw=[];xx=t.tensor(X)
 for i in range(900):
  ix=np.stack([r.choice(idx,B) for r in rng]); y=xx[ix];m=y if mode=='fixed' else t.zeros_like(y) if mode=='constant' else t.tensor(np.stack([r.integers(4,size=(B,3)) for r in mr]));z=net(one(m),pb).reshape(N,B,3,4);probs=z.softmax(-1);lp=z.log_softmax(-1);p=t.stack([t.multinomial(q.reshape(-1,4),1,generator=g).reshape(B,3) for q,g in zip(probs.detach(),ga)]);r=(p==y).float().mean(-1);adv=r-r.mean(1,keepdim=True);loss=-(adv*lp.gather(-1,p[...,None]).squeeze(-1).sum(-1)).mean(1)+.02*(probs*lp).sum(-1).mean((1,2));opt.zero_grad();loss.sum().backward();opt.step();raw.append(np.concatenate([ix[...,None],m.numpy(),p.numpy()],-1).astype('uint8'))
 with t.no_grad():
  # enumerate every independent state-message pair for random baseline
  m=xx.expand(N,-1,-1) if mode in ('fixed','random') else t.zeros((N,64,3),dtype=t.long);p=net(one(m),pb).reshape(N,64,3,4).argmax(-1).numpy()
  if mode=='random':a=(p[:,:,None,:]==X[None,None,:,:]).all(-1).mean(1)
  else:a=(p==X).all(-1)
  rows=[dict(seed=s,train=float(a[i,tr].mean()),test=float(a[i,~tr].mean()),full=float(a[i].mean())) for i,s in enumerate(seeds)]
 np.savez_compressed(R/'logs'/f'control_{mode}.npz',events=np.stack(raw),message=m.numpy(),prediction=p,state=X,train=tr,seeds=seeds);np.savez_compressed(R/'models'/f'control_{mode}.npz',**{f'b{i}':v.detach().numpy() for i,v in enumerate(pb)});(R/'results'/f'control_{mode}.json').write_text(json.dumps(rows,indent=2));print(mode,np.mean([r['test'] for r in rows]),flush=True)
