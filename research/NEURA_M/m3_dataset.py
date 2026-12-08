"""Finite, canonical graph/set benchmark. No target labels enter encoder features."""
import itertools as it
import json, hashlib, pathlib, sys
import numpy as np

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def canonical_graph(a,m):
    n=len(m)
    return min(''.join(str(int(x)) for x in m[list(p)])+''.join(str(int(x)) for x in a[np.ix_(p,p)].ravel()) for p in it.permutations(range(n)))

def graph_labels(a,m):
    n=len(m)
    return [int(np.any(a & m[:,None] & m[None,:])),int(any(a[i,j] and a[j,k] and a[k,i] for i,j,k in it.permutations(range(n),3))),int(np.max(a.sum(axis=1))>=2),int(m.sum()%2)]

def graph_features(a,m):
    n=len(m);x=np.zeros((5,7),dtype=float)
    x[:n]=np.stack([m,np.ones(n),a.sum(0)/4,a.sum(1)/4,(a.T@m)/4,(a@m)/4,(a*a.T).sum(1)/4],axis=1)
    return x

def set_labels(v):
    a,b,c=v.T.astype(bool)
    return [int(np.any(a&b)),int(not np.any(a&~c)),int(b.sum()>c.sum()),int((a^c).sum()%2==0)]

def set_features(v):
    n=len(v);x=np.zeros((5,7),dtype=float);x[:n,:3]=v;x[:n,3]=1
    return x

def sample_partition(records,rng,limit):
    keys=sorted(records)
    if len(keys)>limit:keys=sorted(rng.choice(keys,size=limit,replace=False).tolist())
    return [records[k] for k in keys]

def graph_data(cfg):
    rng=np.random.default_rng(cfg['dataset_seed']);parts={k:{} for k in ['train','motif','size','relation']}
    # Enumerate small undirected training and P4 motifs; use seeded bounded proposals
    # for larger and directed partitions, canonicalize before subsampling.
    for n in [3,4,5]:
        ij=list(it.combinations(range(n),2))
        if n<5:proposals=it.product(range(1<<len(ij)),range(1<<n))
        else:proposals=((int(rng.integers(1<<len(ij))),int(rng.integers(1<<n))) for _ in range(5000))
        for edges,marks in proposals:
            a=np.zeros((n,n),dtype=np.int64)
            for k,(i,j) in enumerate(ij):a[i,j]=a[j,i]=(edges>>k)&1
            m=np.array([(marks>>i)&1 for i in range(n)],dtype=np.int64)
            p='size' if n==5 else 'motif' if n==4 and sorted(a.sum(1))==[1,1,2,2] and int(a.sum())==6 else 'train'
            key=canonical_graph(a,m)
            if key not in parts[p]:parts[p][key]={'id':f'g{n}:{key}','n':n,'a':a.tolist(),'m':m.tolist(),'split':p}
    n=4;ij=list(it.permutations(range(n),2))
    for _ in range(5000):
        edges=int(rng.integers(1<<len(ij)));marks=int(rng.integers(1<<n))
        a=np.zeros((n,n),dtype=np.int64)
        for k,(i,j) in enumerate(ij):a[i,j]=(edges>>k)&1
        if np.array_equal(a,a.T):continue
        m=np.array([(marks>>i)&1 for i in range(n)],dtype=np.int64);key=canonical_graph(a,m)
        if key not in parts['relation']:parts['relation'][key]={'id':f'g{n}:{key}','n':n,'a':a.tolist(),'m':m.tolist(),'split':'relation'}
    return [r for p in parts.values() for r in sample_partition(p,rng,cfg['max_per_partition'])]

def set_data(cfg):
    rng=np.random.default_rng(cfg['dataset_seed']);parts={k:{} for k in ['train','motif','size']}
    for n in [3,4,5]:
        for v in it.combinations_with_replacement(range(8),n):
            p='size' if n==5 else 'motif' if 0 in v and 7 in v else 'train'
            key=''.join(map(str,v));parts[p][key]={'id':f's{n}:{key}','n':n,'v':[[i&1,(i>>1)&1,(i>>2)&1] for i in v],'split':p}
    return [r for p in parts.values() for r in sample_partition(p,rng,cfg['max_per_partition'])]

def build(cfg):
    data={'graph':graph_data(cfg['graph']),'set':set_data(cfg['set'])}
    for domain,rows in data.items():
        assert len({r['id'] for r in rows})==len(rows)
        for r in rows:
            if domain=='graph':
                a=np.array(r['a']);m=np.array(r['m']);r['y']=graph_labels(a,m);r['x']=graph_features(a,m).tolist()
            else:
                v=np.array(r['v']);r['y']=set_labels(v);r['x']=set_features(v).tolist()
        assert {r['n'] for r in rows if r['split']=='train'}=={3,4}
    return data

if __name__=='__main__':
    cfg=json.loads(pathlib.Path(sys.argv[1]).read_text());out=pathlib.Path(sys.argv[2]);data=build(cfg)
    out.write_text(json.dumps(data,separators=(',',':'))+'\n')
    print('M3_DATASET '+json.dumps({'sha256':sha(out),'counts':{d:{s:sum(r['split']==s for r in rows) for s in sorted({r['split'] for r in rows})} for d,rows in data.items()}}),flush=True)
