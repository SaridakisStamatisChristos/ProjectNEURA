"""Independent scalar O5 world, fit, downstream, alias and inference evaluator."""
import argparse,json,math
from pathlib import Path
import numpy as np
SPLITS=("train","iid","reversal","independent","extrapolation","alias_base")
ARMS=("spurious","deconfounded","frozen_o3","no_coupling")
def verify(out,o3,o4):
    cfg=json.loads((out/"o5_protocol.json").read_text());summary=json.loads((out/"summary.json").read_text())
    checks=0;worst=0.;ids=set();rows=[];alias_pairs=0;strict_gap=float("inf")
    def close(a,b,tol=2e-10):
        nonlocal checks,worst
        a=np.asarray(a);b=np.asarray(b);assert a.shape==b.shape
        e=float(np.max(np.abs(a-b))) if a.size else 0.
        assert np.isfinite(e) and e<=tol,(e,tol);worst=max(worst,e);checks+=a.size
    def sensor(f,noise,nuisance,masked):
        z=[]
        for m,n,c in f:
            if masked:c=0.
            z.append([(m+n+2*c)/2,(m-n)/2,(m-n)/2,(m+n-2*c)/2])
        return np.column_stack((np.asarray(z)+noise,nuisance))
    def physics(f,u):
        return np.array([[m*v+c*w,c*v+n*w] for (m,n,c),(v,w) in zip(f,u)])
    def D(x,u):
        return np.array([[v[0],v[1]]+[v[j]*q for j in range(2) for q in z] for z,v in zip(x,u)])
    def mse(p,y):return sum(float(v*v) for v in (p-y).ravel())/y.size
    for root,splits in ((o3,("old_train","old_test","new_train","new_test","new_shift","value_shift")),(o4,("train","test","shift","pairs"))):
        for file in root.glob("seed_*.npz"):
            with np.load(file,allow_pickle=False) as a:
                for s in splits:
                    for f in a[s+"_f"]:
                        k=f.tobytes();assert k not in ids;ids.add(k)
    prior_count=len(ids);assert prior_count==35200
    for phase in ("pilot","confirm"):
        for seed in cfg[phase+"_seeds"]:
            with np.load(out/f"seed_{seed}.npz",allow_pickle=False) as a,np.load(o3/f"seed_{seed-200}.npz",allow_pickle=False) as b,np.load(o4/f"seed_{seed-100}.npz",allow_pickle=False) as c:
                close(a["W_frozen_o3"],b["W"]+b["C128"]);close(a["dir_frozen_o4"],c["dir_learned"])
                close(a["head_class"],c["head_learned_class_32"]);close(a["head_energy"],c["head_learned_energy_32"])
                close(a["constant_energy"],float(c["train_yenergy"].mean()))
                for s in SPLITS:
                    f=a[s+"_f"];u=a[s+"_u"];q=a[s+"_q"];bias=a[s+"_bias"];scale=a[s+"_scale"]
                    assert len(f)==(256 if s=="train" else 128)
                    close(physics(f,u),a[s+"_y"])
                    close(sensor(f,a[s+"_noise"],a[s+"_nuisance"],s=="alias_base"),a[s+"_x"])
                    close(np.array([1. if qq*cc+bb>0 else -1. for (_,_,cc),qq,bb in zip(f,q,bias)]),a[s+"_yclass"])
                    close(np.array([ss*cc**2 for (_,_,cc),ss in zip(f,scale)]),a[s+"_yenergy"])
                    assert np.all((f[:,:2]>=.45)&(f[:,:2]<1.35)) and np.all(abs(u)<=1)
                    assert np.all(np.isin(q,[-1.,1.])) and np.all(abs(bias)<=.5) and np.all((scale>=.5)&(scale<=1.5))
                    if s in ("train","iid"):assert not np.any((f[:,0]>=1)&(f[:,1]>=1))
                    else:assert np.all(f[:,:2]>=1)
                    lo,hi=(.7,.9) if s=="extrapolation" else (.2,.6)
                    assert np.all((np.abs(f[:,2])>=lo)&(np.abs(f[:,2])<hi))
                    expected=a[s+"_nuisance_residual"]
                    if s in ("train","iid","reversal"):expected=expected+(3 if s!="reversal" else -3)*f[:,2]
                    close(expected,a[s+"_nuisance"][:,0])
                    for frow in f:
                        k=frow.tobytes();assert k not in ids;ids.add(k)
                train=a["train_x"];perm=a["permutation"]
                assert np.array_equal(np.sort(perm),np.arange(len(perm)))
                assert np.array_equal(perm,np.random.default_rng(np.random.SeedSequence([seed,7598])).permutation(len(perm)))
                dx=train.copy();dx[:,4]=train[perm,4];close(dx,a["deconfounded_train_x"])
                for arm,x in (("spurious",train),("deconfounded",dx)):
                    X=D(x,a["train_u"]);W=a["W_"+arm]
                    close(X.T@(X@W-a["train_y"])+.1*W,np.zeros_like(W))
                m={"train/corr":float(np.corrcoef(a["train_f"][:,2],train[:,4])[0,1]),
                   "train/deconfounded_corr":float(np.corrcoef(a["train_f"][:,2],dx[:,4])[0,1])}
                for s in SPLITS[1:]:
                    x=a[s+"_x"];f=a[s+"_f"];u=a[s+"_u"];y=a[s+"_y"];X=D(x,u)
                    for arm in ARMS:
                        p=f[:,:2]*u if arm=="no_coupling" else X@a["W_"+arm]
                        close(p,a[f"{s}_{arm}"]);m[f"{s}/{arm}"]=mse(p,y)
                    z=x@a["dir_frozen_o4"];close(z,a[s+"_z"])
                    pc=np.asarray([[1,bb,qq,zz,qq*zz] for bb,qq,zz in zip(a[s+"_bias"],a[s+"_q"],z)])@a["head_class"]
                    pe=np.asarray([[1,ss,zz,zz**2,ss*zz**2] for ss,zz in zip(a[s+"_scale"],z)])@a["head_energy"]
                    close(pc,a[s+"_class_pred"]);close(pe,a[s+"_energy_pred"])
                    m[f"{s}/class"]=float(np.mean((pc>0)==(a[s+"_yclass"]>0)))
                    m[f"{s}/energy"]=mse(pe,a[s+"_yenergy"]);m[f"{s}/constant_energy"]=mse(np.full(len(z),float(a["constant_energy"])),a[s+"_yenergy"])
                    m[f"{s}/corr"]=float(np.corrcoef(f[:,2],x[:,4])[0,1])
                f=a["alias_base_f"];u=a["alias_base_u"];ff=a["alias_flip_f"]
                close(ff[:,:2],f[:,:2]);close(ff[:,2],-f[:,2])
                close(sensor(ff,a["alias_base_noise"],a["alias_base_nuisance"],True),a["alias_flip_x"])
                assert np.array_equal(a["alias_base_x"],a["alias_flip_x"])
                yy=physics(ff,u);close(yy,a["alias_flip_y"]);y=a["alias_base_y"]
                assert np.all(np.any(y!=yy,axis=1))
                # Midpoint decomposition gives the universal error lower bound.
                midpoint=(y+yy)/2;bound=np.sum((y-yy)**2,axis=1)/8
                close(bound,a["alias_bound"]);close(bound,f[:,2]**2*np.sum(u**2,axis=1)/2)
                close(midpoint,f[:,:2]*u)
                close(a["alias_sign_base"],(f[:,2]>0).astype(int));close(a["alias_sign_flip"],(ff[:,2]>0).astype(int))
                assert np.all(a["alias_sign_base"]+a["alias_sign_flip"]==1)
                for arm in ARMS:
                    p=a["alias_base_"+arm]
                    loss=np.array([sum(float(t*t) for t in (p0-y0))+sum(float(t*t) for t in (p0-y1)) for p0,y0,y1 in zip(p,y,yy)])/4
                    close(loss,a["alias_pair_loss_"+arm])
                    close(loss-bound,np.sum((p-midpoint)**2,axis=1)/2)
                    assert np.all(loss>=bound-1e-12)
                    if arm=="no_coupling":close(loss,bound)
                    m["alias/pair_"+arm]=float(loss.mean())
                m["alias/bound"]=float(bound.mean());m["alias/sign_ceiling"]=.5
                strict_gap=min(strict_gap,float(bound.min()));alias_pairs+=len(f)
                given=summary["phases"][phase]["seed_metrics"][str(seed)]
                assert m.keys()==given.keys()
                for k,v in m.items():close(v,given[k])
                if phase=="confirm":
                    rows.append([.9*m["reversal/spurious"]-m["reversal/deconfounded"],.9*m["independent/spurious"]-m["independent/deconfounded"],
                                 .9*m["extrapolation/no_coupling"]-m["extrapolation/frozen_o3"],m["reversal/class"]-.8,
                                 .9*m["reversal/constant_energy"]-m["reversal/energy"]])
    x=np.asarray(rows);ix=np.random.default_rng(7599).integers(20,size=(10000,20));p=[];cs=summary["contrasts"]
    for j,c in enumerate(cs):
        z=x[:,j];pos=int(sum(z>0));n=int(sum(z!=0))
        p.append(sum(math.comb(n,k) for k in range(pos,n+1))/2**n if n else 1.)
        close(np.mean(z),c["mean"]);close(np.median(z),c["median"]);close(np.quantile(np.mean(z[ix],axis=1),[.025,.975]),c["ci"])
        close(p[-1],c["p"]);assert pos==c["positive"]
    adj=[0.]*len(p);prev=0.
    for rank,j in enumerate(sorted(range(len(p)),key=p.__getitem__)):
        prev=max(prev,min(1.,p[j]*(len(p)-rank)));adj[j]=prev
    for j,c in enumerate(cs):
        close(adj[j],c["holm"]);assert c["supported"]==(c["median"]>0 and c["ci"][0]>0 and adj[j]<.05)
    assert summary["outcome"]==("SUPPORTED_BOUNDED" if all(c["supported"] for c in cs) else "NOT_SUPPORTED")
    assert alias_pairs==3200 and strict_gap>0
    result={"checks":checks,"max_absolute_error":worst,"new_unique_latent_identities":len(ids)-prior_count,"prior_latent_identities":prior_count,
            "alias_pairs":alias_pairs,"minimum_positive_alias_mse_bound":strict_gap,"alias_bound_and_equality":"PASS","seeds":25,"inference":"PASS","status":"PASS"}
    (out/"verification.json").write_text(json.dumps(result,indent=2)+"\n");print("O5_VERIFY",json.dumps(result),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);p.add_argument("o3",type=Path);p.add_argument("o4",type=Path);a=p.parse_args();verify(a.out,a.o3,a.o4)
