"""O4: downstream task heads on a frozen learned coupling coordinate."""
import argparse,json,math,os,platform,sys,time
from pathlib import Path
import numpy as np
CFG=json.loads((Path(__file__).parent/"o4_protocol.json").read_text())
H=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float)/2
ARMS=("learned","random","nuisance","own","raw","oracle")
SPLITS=("train","test","shift","pairs")
BUDGETS=(8,32,128)
def unit(w):
    return w/np.linalg.norm(w)
def sensor(f,noise,nuisance):
    m,n,c=f.T
    return np.column_stack((np.column_stack((m,c,c,n))@H+noise,nuisance))
def world(seed,s):
    r=np.random.default_rng(np.random.SeedSequence([seed,7400,SPLITS.index(s)]))
    n=CFG["split"][s];cl=np.array([[0,0],[0,1],[1,0]])[r.integers(3,size=n)]
    if s!="train":cl[:]=1
    mass=.45+.55*cl+r.uniform(0,.35,(n,2))
    lo,hi=(.7,.9) if s=="shift" else (.2,.6)
    c=r.choice([-1.,1.],n)*r.uniform(lo,hi,n)
    f=np.column_stack((mass,c));noise=r.normal(0,.02,(n,4));nuisance=r.normal(size=(n,2))
    q=r.choice([-1.,1.],n);bias=r.uniform(-.5,.5,n);scale=r.uniform(.5,1.5,n)
    x=sensor(f,noise,nuisance)
    yclass=np.where(q*c+bias>0,1.,-1.);yenergy=scale*c*c
    return dict(x=x,f=f,noise=noise,nuisance=nuisance,q=q,bias=bias,scale=scale,yclass=yclass,yenergy=yenergy)
def directions(old,seed):
    W=old["W"][2:].reshape(2,6,2)
    C=(old["W"]+old["C128"])[2:].reshape(2,6,2)
    return {"learned":unit(C[0,:,1]+C[1,:,0]),"own":unit(W[0,:,0]+W[1,:,1]),
            "random":unit(np.random.default_rng(np.random.SeedSequence([seed,7498])).normal(size=6)),
            "nuisance":np.eye(6)[4]}
def encode(v,arm,dirs):
    if arm=="raw":return v["x"]
    if arm=="oracle":return v["f"][:,2:3]
    return (v["x"]@dirs[arm])[:,None]
def design(v,z,task):
    n=len(z)
    if task=="class":
        return np.column_stack((np.ones(n),v["bias"],v["q"],z,v["q"][:,None]*z))
    i,j=np.triu_indices(z.shape[1]);s=z[:,i]*z[:,j]
    return np.column_stack((np.ones(n),v["scale"],z,s,v["scale"][:,None]*s))
def ridge(X,y):return np.linalg.solve(X.T@X+.1*np.eye(X.shape[1]),X.T@y)
def kmeans(z):
    c=np.array([z.min(),z.max()])
    for _ in range(100):
        lab=np.argmin(np.abs(z[:,None]-c),axis=1)
        new=np.array([z[lab==i].mean() if np.any(lab==i) else c[i] for i in range(2)])
        if np.array_equal(new,c):break
        c=new
    return np.sort(c)
def cluster_acc(z,c,f):
    p=np.argmin(np.abs(z[:,None]-c),axis=1)
    acc=np.mean(p==(f[:,2]>0))
    return float(max(acc,1-acc))
def heads(data,dirs):
    v=data["train"];weights={}
    for arm in ARMS:
        z=encode(v,arm,dirs)
        for task in ("class","energy"):
            X=design(v,z,task);y=v["y"+task]
            for b in BUDGETS:weights[f"head_{arm}_{task}_{b}"]=ridge(X[:b],y[:b])
    return weights
def trial(seed,oldroot,out):
    d={s:world(seed,s) for s in SPLITS}
    with np.load(oldroot/f"seed_{seed-100}.npz",allow_pickle=False) as old:
        dirs=directions(old,seed);centers=kmeans(old["new_train_x"]@dirs["learned"])
    W=heads(d,dirs)
    poison={s:{**v,"yclass":np.full_like(v["yclass"],np.nan),"yenergy":np.full_like(v["yenergy"],np.nan)} if s!="train" else v for s,v in d.items()}
    w2=heads(poison,dirs);assert all(np.array_equal(v,w2[k]) for k,v in W.items())
    a={f"{s}_{k}":v for s,record in d.items() for k,v in record.items()}
    a.update(W);a.update({"dir_"+k:v for k,v in dirs.items()});a["centers"]=centers
    result={}
    for s in ("test","shift"):
        v=d[s]
        for arm in ARMS:
            z=encode(v,arm,dirs);a[f"{s}_{arm}_z"]=z
            for task in ("class","energy"):
                X=design(v,z,task);y=v["y"+task]
                for b in BUDGETS:
                    p=X@W[f"head_{arm}_{task}_{b}"];a[f"{s}_{arm}_{task}_{b}"]=p
                    result[f"{s}/{arm}/{task}/{b}"]=float(np.mean((p>0)==(y>0)) if task=="class" else np.mean((p-y)**2))
        result[s+"/cluster"]=cluster_acc(v["x"]@dirs["learned"],centers,v["f"])
    v=d["pairs"];ff=v["f"].copy();ff[:,2]*=-1
    a["flip_f"]=ff;a["flip_x"]=sensor(ff,v["noise"],v["nuisance"])
    a["nuisance_x"]=sensor(v["f"],v["noise"],v["nuisance"]+1)
    dz=(a["flip_x"]-v["x"])@dirs["learned"];dn=(a["nuisance_x"]-v["x"])@dirs["learned"]
    a["flip_delta_z"]=dz;a["nuisance_delta_z"]=dn
    result["flip_agreement"]=float(np.mean(np.sign(dz)==np.sign(ff[:,2]-v["f"][:,2])))
    result["nuisance_ratio"]=float(np.median(np.abs(dn)/np.maximum(np.abs(dz),1e-12)))
    np.savez_compressed(out/f"seed_{seed}.npz",**a)
    return result
def inference(rows):
    controls=("random","nuisance","own")
    names=[f"class_vs_{c}" for c in controls]+[f"energy_vs_{c}" for c in controls]+["cluster","causal"]
    x=np.array([[r["test/learned/class/32"]-r[f"test/{c}/class/32"]-.05 for c in controls]+
                [.9*r[f"test/{c}/energy/32"]-r["test/learned/energy/32"] for c in controls]+
                [r["test/cluster"]-.8,r["flip_agreement"]-.9] for r in rows])
    ix=np.random.default_rng(7499).integers(len(x),size=(10000,len(x)))
    ci=np.quantile(x[ix].mean(1),[.025,.975],axis=0);p=[]
    for col in x.T:
        n=int(np.count_nonzero(col));k=int(np.count_nonzero(col>0))
        p.append(sum(math.comb(n,j) for j in range(k,n+1))/2**n if n else 1.)
    adj=[0.]*len(p);running=0.
    for rank,i in enumerate(np.argsort(p)):
        running=max(running,min(1.,p[i]*(len(p)-rank)));adj[i]=running
    return [{"contrast":name,"mean":float(x[:,i].mean()),"median":float(np.median(x[:,i])),
             "ci":ci[:,i].tolist(),"positive":int((x[:,i]>0).sum()),"p":p[i],"holm":adj[i],
             "supported":bool(np.median(x[:,i])>0 and ci[0,i]>0 and adj[i]<.05)}
            for i,name in enumerate(names)]
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--o3",type=Path,required=True);args=p.parse_args()
    o=args.out;o.mkdir(parents=True,exist_ok=True);start=time.monotonic();phases={}
    for phase in ("pilot","confirm"):
        rows={str(seed):trial(seed,args.o3,o) for seed in CFG[phase+"_seeds"]}
        phases[phase]={"seed_metrics":rows,"medians":{k:float(np.median([r[k] for r in rows.values()])) for k in next(iter(rows.values()))}}
    c=inference(list(phases["confirm"]["seed_metrics"].values()))
    report={"gate":"O4","source_commit":os.environ.get("GITHUB_SHA","local"),"python":sys.version,
            "numpy":np.__version__,"platform":platform.platform(),"seconds":time.monotonic()-start,
            "head_fits":900,"poison_repeat_fits":900,"phases":phases,"contrasts":c,
            "outcome":"SUPPORTED_BOUNDED" if all(v["supported"] for v in c) else "NOT_SUPPORTED"}
    (o/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("O4_RESULT",json.dumps({"medians":phases["confirm"]["medians"],"contrasts":c,"outcome":report["outcome"]}),flush=True)
if __name__=="__main__":main()
