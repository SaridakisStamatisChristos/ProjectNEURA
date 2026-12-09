"""O5: stress-test frozen O3/O4 and matched nuisance-deconfounding controls."""
import argparse,json,math,os,platform,sys,time
from pathlib import Path
import numpy as np
CFG=json.loads((Path(__file__).parent/"o5_protocol.json").read_text())
H=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float)/2
SPLITS=("train","iid","reversal","independent","extrapolation","alias_base")
ARMS=("spurious","deconfounded","frozen_o3","no_coupling")
def sensor(f,noise,nuisance,masked=False):
    m,n,c=f.T
    if masked:c=np.zeros_like(c)
    return np.column_stack((np.column_stack((m,c,c,n))@H+noise,nuisance))
def physics(f,u):
    m,n,c=f.T
    return np.column_stack((m*u[:,0]+c*u[:,1],c*u[:,0]+n*u[:,1]))
def world(seed,s):
    r=np.random.default_rng(np.random.SeedSequence([seed,7500,SPLITS.index(s)]))
    n=256 if s=="train" else 128
    cl=np.array([[0,0],[0,1],[1,0]])[r.integers(3,size=n)]
    if s not in ("train","iid"):cl[:]=1
    mass=.45+.55*cl+r.uniform(0,.35,(n,2))
    lo,hi=(.7,.9) if s=="extrapolation" else (.2,.6)
    c=r.choice([-1.,1.],n)*r.uniform(lo,hi,n);f=np.column_stack((mass,c))
    noise=r.normal(0,.08,(n,4))
    if s in ("train","iid","reversal"):
        resid=r.normal(0,.03,n);n1=(3 if s!="reversal" else -3)*c+resid
    else:resid=r.normal(0,1.3,n);n1=resid
    nuisance=np.column_stack((n1,r.normal(size=n)))
    x=sensor(f,noise,nuisance,s=="alias_base");u=r.uniform(-1,1,(n,2))
    q=r.choice([-1.,1.],n);bias=r.uniform(-.5,.5,n);scale=r.uniform(.5,1.5,n)
    return dict(x=x,f=f,noise=noise,nuisance=nuisance,nuisance_residual=resid,u=u,y=physics(f,u),
                q=q,bias=bias,scale=scale,yclass=np.where(q*c+bias>0,1.,-1.),yenergy=scale*c*c)
def design(x,u):
    return np.column_stack((u,(u[:,:,None]*x[:,None,:]).reshape(len(x),-1)))
def ridge(X,y):return np.linalg.solve(X.T@X+.1*np.eye(X.shape[1]),X.T@y)
def fit(d,seed):
    v=d["train"];x=v["x"].copy();perm=np.random.default_rng(np.random.SeedSequence([seed,7598])).permutation(len(x))
    x[:,4]=x[perm,4]
    return {"W_spurious":ridge(design(v["x"],v["u"]),v["y"]),
            "W_deconfounded":ridge(design(x,v["u"]),v["y"]),"deconfounded_train_x":x,"permutation":perm}
def downstream(v,w,hc,he):
    z=v["x"]@w;z2=z*z
    Xc=np.column_stack((np.ones(len(z)),v["bias"],v["q"],z,v["q"]*z))
    Xe=np.column_stack((np.ones(len(z)),v["scale"],z,z2,v["scale"]*z2))
    return z,Xc@hc,Xe@he
def trial(seed,o3,o4,out):
    d={s:world(seed,s) for s in SPLITS};m=fit(d,seed)
    poison={s:{**v,"y":np.full_like(v["y"],np.nan)} if s!="train" else v for s,v in d.items()}
    pm=fit(poison,seed);assert all(np.array_equal(v,pm[k]) for k,v in m.items())
    with np.load(o3/f"seed_{seed-200}.npz",allow_pickle=False) as a:
        W3=a["W"]+a["C128"]
    with np.load(o4/f"seed_{seed-100}.npz",allow_pickle=False) as a:
        w=a["dir_learned"];hc=a["head_learned_class_32"];he=a["head_learned_energy_32"];const=float(a["train_yenergy"].mean())
    a={f"{s}_{k}":v for s,record in d.items() for k,v in record.items()}
    a.update(m);a.update({"W_frozen_o3":W3,"dir_frozen_o4":w,"head_class":hc,"head_energy":he,"constant_energy":np.array(const)})
    result={"train/corr":float(np.corrcoef(d["train"]["f"][:,2],d["train"]["x"][:,4])[0,1]),
            "train/deconfounded_corr":float(np.corrcoef(d["train"]["f"][:,2],m["deconfounded_train_x"][:,4])[0,1])}
    for s in SPLITS[1:]:
        v=d[s];X=design(v["x"],v["u"]);noc=v["f"][:,:2]*v["u"]
        predictions={"spurious":X@m["W_spurious"],"deconfounded":X@m["W_deconfounded"],"frozen_o3":X@W3,"no_coupling":noc}
        for arm,p in predictions.items():
            a[f"{s}_{arm}"]=p;result[f"{s}/{arm}"]=float(np.mean((p-v["y"])**2))
        z,pc,pe=downstream(v,w,hc,he)
        a[f"{s}_z"]=z;a[f"{s}_class_pred"]=pc;a[f"{s}_energy_pred"]=pe
        result[f"{s}/class"]=float(np.mean((pc>0)==(v["yclass"]>0)))
        result[f"{s}/energy"]=float(np.mean((pe-v["yenergy"])**2))
        result[f"{s}/constant_energy"]=float(np.mean((const-v["yenergy"])**2))
        result[f"{s}/corr"]=float(np.corrcoef(v["f"][:,2],v["x"][:,4])[0,1])
    v=d["alias_base"];ff=v["f"].copy();ff[:,2]*=-1
    xx=sensor(ff,v["noise"],v["nuisance"],True);yy=physics(ff,v["u"])
    assert np.array_equal(xx,v["x"]) and np.all(np.any(yy!=v["y"],axis=1))
    a["alias_flip_f"]=ff;a["alias_flip_x"]=xx;a["alias_flip_y"]=yy
    a["alias_sign_base"]=(v["f"][:,2]>0).astype(np.int8);a["alias_sign_flip"]=(ff[:,2]>0).astype(np.int8)
    bound=v["f"][:,2]**2*np.sum(v["u"]**2,axis=1)/2
    a["alias_bound"]=bound
    for arm in ARMS:
        p=a["alias_base_"+arm]
        loss=(np.sum((p-v["y"])**2,axis=1)+np.sum((p-yy)**2,axis=1))/4
        a[f"alias_pair_loss_{arm}"]=loss
        assert np.all(loss>=bound-1e-12)
        result["alias/pair_"+arm]=float(loss.mean())
    assert np.allclose(a["alias_pair_loss_no_coupling"],bound,rtol=0,atol=1e-12)
    result["alias/bound"]=float(bound.mean());result["alias/sign_ceiling"]=.5
    np.savez_compressed(out/f"seed_{seed}.npz",**a)
    return result
def inference(rows):
    x=np.array([[.9*r["reversal/spurious"]-r["reversal/deconfounded"],
                 .9*r["independent/spurious"]-r["independent/deconfounded"],
                 .9*r["extrapolation/no_coupling"]-r["extrapolation/frozen_o3"],
                 r["reversal/class"]-.8,.9*r["reversal/constant_energy"]-r["reversal/energy"]] for r in rows])
    ix=np.random.default_rng(7599).integers(len(x),size=(10000,len(x)));ci=np.quantile(x[ix].mean(1),[.025,.975],axis=0);p=[]
    for col in x.T:
        n=int(np.count_nonzero(col));k=int(np.count_nonzero(col>0))
        p.append(sum(math.comb(n,j) for j in range(k,n+1))/2**n if n else 1.)
    adj=[0.]*len(p);running=0.
    for rank,i in enumerate(np.argsort(p)):
        running=max(running,min(1.,p[i]*(len(p)-rank)));adj[i]=running
    names=("deconfounded_reversal","deconfounded_independent","frozen_o3_extrapolation","frozen_o4_class_reversal","frozen_o4_energy_reversal")
    return [{"contrast":name,"mean":float(x[:,i].mean()),"median":float(np.median(x[:,i])),
             "ci":ci[:,i].tolist(),"positive":int((x[:,i]>0).sum()),"p":p[i],"holm":adj[i],
             "supported":bool(np.median(x[:,i])>0 and ci[0,i]>0 and adj[i]<.05)}
            for i,name in enumerate(names)]
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--o3",type=Path,required=True);p.add_argument("--o4",type=Path,required=True);args=p.parse_args()
    o=args.out;o.mkdir(parents=True,exist_ok=True);start=time.monotonic();phases={}
    for phase in ("pilot","confirm"):
        rows={str(seed):trial(seed,args.o3,args.o4,o) for seed in CFG[phase+"_seeds"]}
        phases[phase]={"seed_metrics":rows,"medians":{k:float(np.median([r[k] for r in rows.values()])) for k in next(iter(rows.values()))}}
    c=inference(list(phases["confirm"]["seed_metrics"].values()))
    report={"gate":"O5","source_commit":os.environ.get("GITHUB_SHA","local"),"python":sys.version,
            "numpy":np.__version__,"platform":platform.platform(),"seconds":time.monotonic()-start,
            "new_fits":50,"poison_repeat_fits":50,"alias_pairs":3200,"phases":phases,"contrasts":c,
            "outcome":"SUPPORTED_BOUNDED" if all(v["supported"] for v in c) else "NOT_SUPPORTED",
            "alias_outcome":"REFUTED_WITH_WITNESS: universal identifiability under masked observations"}
    (o/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("O5_RESULT",json.dumps({"medians":phases["confirm"]["medians"],"contrasts":c,"outcome":report["outcome"]}),flush=True)
if __name__=="__main__":main()
