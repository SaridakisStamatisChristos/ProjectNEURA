"""Independent O4 evaluator; no producer imports."""
import argparse,json,math
from pathlib import Path
import numpy as np
ARMS=("learned","random","nuisance","own","raw","oracle")
def verify(out,oldroot):
    cfg=json.loads((out/"o4_protocol.json").read_text());summary=json.loads((out/"summary.json").read_text())
    checks=0;worst=0.;ids=set();rows=[]
    def close(a,b,tol=2e-10):
        nonlocal checks,worst
        a=np.asarray(a);b=np.asarray(b);assert a.shape==b.shape
        e=float(np.max(np.abs(a-b))) if a.size else 0.
        assert np.isfinite(e) and e<=tol,(e,tol);worst=max(worst,e);checks+=a.size
    def unit(v):return v/np.sqrt(np.dot(v,v))
    def sensor(f,noise,nuisance):
        z=[[(m+n+2*c)/2,(m-n)/2,(m-n)/2,(m+n-2*c)/2] for m,n,c in f]
        return np.column_stack((np.asarray(z)+noise,nuisance))
    def design(z,q,b,s,task):
        if task=="class":return np.asarray([[1.,bb,qq,*r,*[qq*t for t in r]] for r,qq,bb in zip(z,q,b)])
        result=[]
        for r,ss in zip(z,s):
            terms=[r[i]*r[j] for i in range(len(r)) for j in range(i,len(r))]
            result.append([1.,ss,*r,*terms,*[ss*t for t in terms]])
        return np.array(result)
    # O3 latent states were observed before O4; new continuous state identities must not overlap.
    for file in oldroot.glob("seed_*.npz"):
        with np.load(file,allow_pickle=False) as old:
            for s in ("old_train","old_test","new_train","new_test","new_shift","value_shift"):
                ids.update(v.tobytes() for v in old[s+"_f"])
    old_count=len(ids);assert old_count==22400
    for phase in ("pilot","confirm"):
        for seed in cfg[phase+"_seeds"]:
            with np.load(out/f"seed_{seed}.npz",allow_pickle=False) as a,np.load(oldroot/f"seed_{seed-100}.npz",allow_pickle=False) as old:
                w=old["W"]+old["C128"]
                close(a["dir_learned"],unit(w[2:8,1]+w[8:14,0]))
                w0=old["W"];close(a["dir_own"],unit(w0[2:8,0]+w0[8:14,1]))
                close(a["dir_random"],unit(np.random.default_rng(np.random.SeedSequence([seed,7498])).normal(size=6)))
                close(a["dir_nuisance"],[0,0,0,0,1,0])
                z=old["new_train_x"]@a["dir_learned"];c=[min(z),max(z)]
                for _ in range(100):
                    groups=[[float(t) for t in z if (abs(t-c[0])<=abs(t-c[1]))==(i==0)] for i in range(2)]
                    new=[sum(g)/len(g) if g else c[i] for i,g in enumerate(groups)]
                    if np.max(np.abs(np.asarray(new)-c))<1e-14:c=new;break
                    c=new
                close(a["centers"],sorted(c))
                for s in ("train","test","shift","pairs"):
                    f=a[s+"_f"];q=a[s+"_q"];b=a[s+"_bias"];scale=a[s+"_scale"]
                    assert len(f)==cfg["split"][s]
                    close(sensor(f,a[s+"_noise"],a[s+"_nuisance"]),a[s+"_x"])
                    # independent physical evaluation by unit action followed by context/load
                    yc=np.asarray([1. if qq*cc+bb>0 else -1. for (_,_,cc),qq,bb in zip(f,q,b)])
                    ye=np.asarray([ss*cc**2 for (_,_,cc),ss in zip(f,scale)])
                    close(yc,a[s+"_yclass"]);close(ye,a[s+"_yenergy"])
                    assert np.all(np.isin(q,[-1.,1.])) and np.all(abs(b)<=.5) and np.all((scale>=.5)&(scale<=1.5))
                    assert np.all((f[:,:2]>=.45)&(f[:,:2]<1.35))
                    if s=="train":assert not np.any((f[:,0]>=1)&(f[:,1]>=1))
                    else:assert np.all(f[:,:2]>=1)
                    lo,hi=(.7,.9) if s=="shift" else (.2,.6)
                    assert np.all((np.abs(f[:,2])>=lo)&(np.abs(f[:,2])<hi))
                    for frow in f:
                        k=frow.tobytes();assert k not in ids;ids.add(k)
                def features(s,arm):
                    if arm=="raw":return a[s+"_x"]
                    if arm=="oracle":return a[s+"_f"][:,2:3]
                    return (a[s+"_x"]@a["dir_"+arm])[:,None]
                metrics={}
                for arm in ARMS:
                    z=features("train",arm)
                    for task in ("class","energy"):
                        X=design(z,a["train_q"],a["train_bias"],a["train_scale"],task)
                        y=a["train_y"+task]
                        for b in (8,32,128):
                            W=a[f"head_{arm}_{task}_{b}"]
                            close(X[:b].T@(X[:b]@W-y[:b])+.1*W,np.zeros_like(W))
                            for s in ("test","shift"):
                                zz=features(s,arm);close(zz,a[f"{s}_{arm}_z"])
                                pred=design(zz,a[s+"_q"],a[s+"_bias"],a[s+"_scale"],task)@W
                                close(pred,a[f"{s}_{arm}_{task}_{b}"]);yt=a[s+"_y"+task]
                                if task=="class":m=sum((v>0)==(t>0) for v,t in zip(pred,yt))/len(yt)
                                else:m=sum(float((v-t)**2) for v,t in zip(pred,yt))/len(yt)
                                metrics[f"{s}/{arm}/{task}/{b}"]=float(m)
                for s in ("test","shift"):
                    zz=features(s,"learned").ravel();lab=abs(zz-c[0])>abs(zz-c[1])
                    acc=float(np.mean(lab==(a[s+"_f"][:,2]>0)));metrics[s+"/cluster"]=max(acc,1-acc)
                f=a["pairs_f"];ff=a["flip_f"];close(ff[:,:2],f[:,:2]);close(ff[:,2],-f[:,2])
                close(a["flip_x"],sensor(ff,a["pairs_noise"],a["pairs_nuisance"]))
                close(a["nuisance_x"],sensor(f,a["pairs_noise"],a["pairs_nuisance"]+1))
                dz=(a["flip_x"]-a["pairs_x"])@a["dir_learned"];dn=(a["nuisance_x"]-a["pairs_x"])@a["dir_learned"]
                close(dz,a["flip_delta_z"]);close(dn,a["nuisance_delta_z"])
                metrics["flip_agreement"]=float(np.mean(np.sign(dz)==np.sign(ff[:,2]-f[:,2])))
                metrics["nuisance_ratio"]=float(np.median(abs(dn)/np.maximum(abs(dz),1e-12)))
                given=summary["phases"][phase]["seed_metrics"][str(seed)]
                assert metrics.keys()==given.keys()
                for k,v in metrics.items():close(v,given[k])
                if phase=="confirm":
                    ctr=("random","nuisance","own")
                    rows.append([metrics["test/learned/class/32"]-metrics[f"test/{c}/class/32"]-.05 for c in ctr]+
                                [.9*metrics[f"test/{c}/energy/32"]-metrics["test/learned/energy/32"] for c in ctr]+
                                [metrics["test/cluster"]-.8,metrics["flip_agreement"]-.9])
    x=np.asarray(rows);ix=np.random.default_rng(7499).integers(20,size=(10000,20))
    p=[];cs=summary["contrasts"]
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
    result={"checks":checks,"max_absolute_error":worst,"new_unique_latent_identities":len(ids)-old_count,"prior_latent_identities":old_count,"seeds":25,"inference":"PASS","status":"PASS"}
    (out/"verification.json").write_text(json.dumps(result,indent=2)+"\n");print("O4_VERIFY",json.dumps(result),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);p.add_argument("o3",type=Path);a=p.parse_args();verify(a.out,a.o3)
