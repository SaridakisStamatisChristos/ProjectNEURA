"""O3: prospectively frozen reciprocal-coupling adaptation, CPU ridge models."""
import argparse, hashlib, json, math, os, platform, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent
CFG=json.loads((ROOT/"o3_protocol.json").read_text())
SPLITS=["old_train","old_test","new_train","new_test","new_shift","value_shift"]
H=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float)/2
LAM=.1
def world(seed,split):
    i=SPLITS.index(split); n=CFG["split"][split]
    r=np.random.default_rng(np.random.SeedSequence([seed,7300,i]))
    cl=np.array([[0,0],[0,1],[1,0]])[r.integers(3,size=n)]
    if split in ("new_test","new_shift"): cl[:]=1
    mass=.45+.55*cl+r.uniform(0,.35,(n,2))
    if split=="value_shift": mass=r.uniform(1.5,1.8,(n,2))
    c=np.zeros(n)
    if split.startswith("new"):
        lo,hi=(.7,.9) if split=="new_shift" else (.2,.6)
        c=r.choice([-1.,1.],n)*r.uniform(lo,hi,n)
    f=np.column_stack((mass,c))
    noise=r.normal(0,.02,(n,4)); nuisance=r.normal(size=(n,2))
    x=np.column_stack((np.column_stack((mass[:,0],c,c,mass[:,1]))@H+noise,nuisance))
    u=r.uniform(-1,1,(n,2))
    y=np.column_stack((mass[:,0]*u[:,0]+c*u[:,1],c*u[:,0]+mass[:,1]*u[:,1]))
    return dict(x=x,u=u,y=y,f=f,cl=cl,noise=noise,nuisance=nuisance)
def design(x,u):
    return np.column_stack((u,(u[:,:,None]*x[:,None,:]).reshape(len(x),-1)))
def ridge(X,y):
    return np.linalg.solve(X.T@X+LAM*np.eye(X.shape[1]),X.T@y)
def fit_all(d):
    old=d["old_train"];new=d["new_train"]
    X=design(old["x"],old["u"]);W=ridge(X,old["y"])
    # left singular subspace of the baseline sensor-to-response coefficient map
    A=W[2:].reshape(2,6,2).transpose(1,0,2).reshape(6,4)
    P=np.linalg.svd(A,full_matrices=False)[0][:,:2]
    models={"W":W,"P":P}
    for b in CFG["budgets"]:
        x=np.concatenate((new["x"][:b],old["x"][:b]))
        u=np.concatenate((new["u"][:b],old["u"][:b]))
        y=np.concatenate((new["y"][:b],old["y"][:b]))
        full=design(x,u);res=y-full@W
        models[f"L{b}"]=ridge(design(x@P,u),res)
        models[f"C{b}"]=ridge(full,res)
    return models
def metrics(a):
    rows={}
    for s in SPLITS:
        if s.endswith("train"):continue
        for b in CFG["budgets"]:
            y=a[s+"_y"]
            for arm in CFG["arms"]:
                p=a[f"{s}_{b}_{arm}"]
                rows[f"{s}/{b}/{arm}"]=float(np.mean((p-y)**2))
    return rows
def trial(seed,out):
    d={s:world(seed,s) for s in SPLITS};m=fit_all(d)
    # Fit function receives the dictionary but must never read any test labels.
    poison={s:{**v,"y":np.full_like(v["y"],np.nan)} if not s.endswith("train") else v for s,v in d.items()}
    pm=fit_all(poison)
    assert all(np.array_equal(v,pm[k]) for k,v in m.items())
    a={f"{s}_{k}":v for s,record in d.items() for k,v in record.items()}
    a.update(m)
    for s,v in d.items():
        if s.endswith("train"):continue
        X=design(v["x"],v["u"]);base=X@m["W"]
        for b in CFG["budgets"]:
            preds={"frozen":base,"limited":base+design(v["x"]@m["P"],v["u"])@m[f"L{b}"],
                   "continual":base+X@m[f"C{b}"],"oracle":v["y"].copy()}
            for arm,p in preds.items():a[f"{s}_{b}_{arm}"]=p
    np.savez_compressed(out/f"seed_{seed}.npz",**a)
    return metrics(a)
def infer(rows):
    x=np.array([[.9*r["new_test/128/frozen"]-r["new_test/128/continual"],
         .001+r["old_test/128/frozen"]-r["old_test/128/continual"]] for r in rows])
    ix=np.random.default_rng(7399).integers(len(x),size=(10000,len(x)))
    ci=np.quantile(x[ix].mean(1),[.025,.975],axis=0)
    p=[]
    for col in x.T:
        n=int(np.count_nonzero(col));k=int(np.count_nonzero(col>0))
        p.append(sum(math.comb(n,j) for j in range(k,n+1))/2**n if n else 1.)
    adj=[0.,0.];running=0.
    for rank,i in enumerate(np.argsort(p)):
        running=max(running,min(1.,p[i]*(2-rank)));adj[i]=running
    return [{"contrast":name,"mean":float(x[:,i].mean()),"median":float(np.median(x[:,i])),
             "ci":ci[:,i].tolist(),"positive":int((x[:,i]>0).sum()),"p":p[i],"holm":adj[i],
             "supported":bool(np.median(x[:,i])>0 and ci[0,i]>0 and adj[i]<.05)}
            for i,name in enumerate(("new_relation_improvement","old_retention"))]
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);args=p.parse_args()
    o=args.out;o.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    phases={}
    for phase in ("pilot","confirm"):
        rows={str(seed):trial(seed,o) for seed in CFG[phase+"_seeds"]}
        phases[phase]={"seed_metrics":rows,"medians":{k:float(np.median([r[k] for r in rows.values()])) for k in next(iter(rows.values()))}}
        print(phase,phases[phase]["medians"],flush=True)
    contrasts=infer(list(phases["confirm"]["seed_metrics"].values()))
    report={"gate":"O3","source_commit":os.environ.get("GITHUB_SHA","local"),"python":sys.version,
            "numpy":np.__version__,"platform":platform.platform(),"seconds":time.monotonic()-start,
            "fit_counts":{"old_baseline":25,"limited":75,"continual":75,"poison_repeat":175},
            "parameter_counts":{"baseline":28,"limited_residual":12,"continual_residual":28},
            "phases":phases,"contrasts":contrasts,"outcome":"SUPPORTED_BOUNDED" if all(c["supported"] for c in contrasts) else "NOT_SUPPORTED"}
    (o/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("O3_RESULT",json.dumps({"contrasts":contrasts,"outcome":report["outcome"]}),flush=True)
if __name__=="__main__":main()
