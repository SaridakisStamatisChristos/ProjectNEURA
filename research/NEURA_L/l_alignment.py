"""Supervised adapter inference from paired anchors, no heldout labels used."""
import numpy as np,itertools,json,zipfile,io
from pathlib import Path
R=Path(__file__).parent
perms=np.array(list(itertools.permutations(range(4))));slots=list(itertools.permutations(range(3)))
def fit(src,dst,anchor):
 best=None
 for p in slots:
  maps=[];score=0
  for j,k in enumerate(p):
   counts=(perms[:,src[anchor,k]]==dst[anchor,j]).sum(1);m=perms[counts.argmax()];maps.append(m);score+=counts.max()
  if best is None or score>best[0]:best=(score,p,np.array(maps))
 return best[1],best[2]
def transform(x,p,m):return np.stack([m[j,x[:,k]] for j,k in enumerate(p)],1)
def run(parent=R.parent/'NEURA_Research_Package_v1.2.zip'):
 with zipfile.ZipFile(parent) as z: b=z.read('history/NEURA_Research_Package_v1.1.zip')
 perfect=[];other=[];meta=[];ometa=[]
 with zipfile.ZipFile(io.BytesIO(b)) as z:
  for n in sorted(z.namelist()):
   if not n.startswith('NEURA_J/results/') or not n.endswith('.json') or not ('factor_shaped' in n or 'factor_exact' in n):continue
   rows=[r for r in json.loads(z.read(n)) if r['step']==900];stem=Path(n).stem;d=np.load(io.BytesIO(z.read(f'NEURA_J/logs/{stem}_900_eval.npz')));X=d['state'];assert len(rows)==len(d['message'])
   for i,r in enumerate(rows):
    if r['perfect']:perfect.append(d['message'][i]);meta.append([stem,r['seed']])
    else:other.append(d['message'][i]);ometa.append([stem,r['seed']])
 assert len(perfect)==7
 rng=np.random.default_rng(2301);ix=rng.choice(len(other),7,replace=False);sources=np.array(perfect+[other[i] for i in ix]);names=meta+[ometa[i] for i in ix];targets=np.array(perfect);rows=[];logs=[]
 for i,s in enumerate(sources):
  for j,d in enumerate(targets):
   if i==j:continue
   for rep in range(4):
    r=np.random.default_rng(2301000+i*10000+j*100+rep);perm=r.permutation(64);part=np.arange(64);part[perm[:16]]=r.permutation(perm[:16]);variants={'raw':s,'partial_shuffle':s[part],'full_shuffle':s[perm]};anchor=r.permutation(64)
    for variant,code in variants.items():
     for n in (4,8,16,24):
      a=anchor[:n];h=anchor[n:];p,m=fit(code,d,a);trans=transform(code,p,m);lookup={tuple(code[k]):tuple(d[k]) for k in a};pred=np.array([lookup.get(tuple(v),(-1,-1,-1)) for v in code[h]]);eq=lambda x:float((x==d[h]).all(1).mean());row=dict(source=i,target=j,rep=rep,variant=variant,anchors=n,source_type='perfect' if i<7 else 'nonperfect',raw=eq(code[h]),aligned=eq(trans[h]),lookup=eq(pred),unique=len(np.unique(code,axis=0)),slot_order=list(p),symbol_maps=m.tolist());rows.append(row);logs.append(dict(anchor=a.tolist(),held=h.tolist(),shuffled_order=(np.arange(64) if variant=='raw' else part if variant=='partial_shuffle' else perm).tolist(),prediction=trans.tolist()))
 np.savez_compressed(R/'logs/alignment_codes.npz',states=X,sources=sources,targets=targets);(R/'results/alignment.json').write_text(json.dumps(rows,indent=2));(R/'logs/alignment_trials.json').write_text(json.dumps(logs,separators=(',',':')));(R/'results/alignment_sources.json').write_text(json.dumps(dict(source=names,target=meta),indent=2));
 for typ in ['perfect','nonperfect']:
  for v in ['raw','partial_shuffle','full_shuffle']:
   print(typ,v,[(n,round(np.mean([r['aligned'] for r in rows if r['source_type']==typ and r['variant']==v and r['anchors']==n]),4)) for n in [4,8,16,24]])
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--parent',default=str(R.parent/'history'/'NEURA_Research_Package_v1.2.zip') if (R.parent/'history'/'NEURA_Research_Package_v1.2.zip').exists() else str(R.parent/'NEURA_Research_Package_v1.2.zip'));run(Path(parser.parse_args().parent))
