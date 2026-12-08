"""Independent model replay for new Gamma and variable-length experiments."""
from pathlib import Path
import numpy as np,json
R=Path(__file__).parent;n=0;bad=[];E=np.eye(4,dtype=np.float32);F=np.eye(5,dtype=np.float32)
def check(v,tag):
 global n;n+=1
 if not v:bad.append(tag)
rows=json.loads((R/'results/gamma.json').read_text())
for size in (12,24,48):
 z=np.load(R/'logs'/f'gamma_{size}.npz');w=np.load(R/'models'/f'gamma_{size}.npz');x=z['state'];m=z['messages'];tr=z['train'];p=(E[m].reshape(len(m),64,12)@w['weight']+w['bias']).reshape(-1,64,3,4).argmax(-1);e=z['events'];rs=[r for r in rows if r['examples']==size]
 check(np.array_equal(p,z['prediction']),f'gamma {size} replay');check(np.all((x[e[...,0]]==e[...,4:7]).all(-1)==e[...,7]),f'gamma {size} reward');
 for i,r in enumerate(rs):
  check(np.all(np.isin(e[:,i,:,0],z['subset'][i])) and np.all(tr[i,z['subset'][i]]),f'gamma {size} subset {i}');check(np.array_equal(e[:,i,:,1:4],m[i,e[:,i,:,0]]),f'gamma {size} message {i}');check(float((p[i,~tr[i]]==x[~tr[i]]).all(1).mean())==r['test'],f'gamma {size} metric {i}')
for c in (0,3):
 name=f'relational_{c}';z=np.load(R/'logs'/f'{name}.npz');w=np.load(R/'models'/f'{name}.npz');x=z['state'];tr=z['train'];rows=json.loads((R/'results'/f'{name}.json').read_text());ev=z['events'];check(np.all(tr[ev[...,0]]),name+' train only');check(np.all(np.maximum.accumulate(ev[...,1:6]==4,axis=-1)==(ev[...,1:6]==4)),name+' padding')
 for i,r in enumerate(rows):
  h=np.tanh(z['observations']@w['a0'][i]+w['a1'][i]);alive=np.ones(64,bool);m=[]
  for j in range(5):
   a=(h@w['a4'][i]+w['a5'][i]).argmax(-1);a=np.where(alive,a,4);m.append(a);alive&=a!=4;h=np.tanh(np.column_stack([h,F[a]])@w['a2'][i]+w['a3'][i])
  m=np.stack(m,-1);p=(np.tanh(F[m].reshape(64,25)@w['b0'][i]+w['b1'][i])@w['b2'][i]+w['b3'][i]).reshape(64,3,4).argmax(-1);check(np.array_equal(m,z['message'][i]),name+' sender');check(np.array_equal(p,z['prediction'][i]),name+' receiver');check(np.array_equal((m!=4).sum(1),z['length'][i]),name+' length');check(float((p[~tr]==x[~tr]).all(1).mean())==r['test'],name+' metric')
(R/'results/verification_extra.json').write_text(json.dumps({'checks':n,'failures':bad},indent=2));print(n,bad);assert not bad
