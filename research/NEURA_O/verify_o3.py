"""O3 reference evaluator: no imports from the producer."""
import argparse,json,math,hashlib
from pathlib import Path
import numpy as np
def check(out):
    cfg=json.loads((out/"o3_protocol.json").read_text());summary=json.loads((out/"summary.json").read_text())
    splits=("old_train","old_test","new_train","new_test","new_shift","value_shift")
    checks=0;worst=0.;allids=set();rows=[]
    def close(a,b,tol=2e-10):
        nonlocal checks,worst
        a=np.asarray(a);b=np.asarray(b);assert a.shape==b.shape
        e=float(np.max(np.abs(a-b))) if a.size else 0.
        assert np.isfinite(e) and e<=tol,(e,tol);worst=max(worst,e);checks+=a.size
    def D(x,u):
        return np.array([[v[0],v[1]]+[v[j]*q for j in range(2) for q in z] for z,v in zip(x,u)])
    def normal(X,y,W):
        close(X.T@(X@W-y)+.1*W,np.zeros_like(W))
    for phase in ("pilot","confirm"):
        for seed in cfg[phase+"_seeds"]:
            with np.load(out/f"seed_{seed}.npz",allow_pickle=False) as a:
                for s in splits:
                    f=a[s+"_f"];u=a[s+"_u"];x=a[s+"_x"];noise=a[s+"_noise"]
                    assert len(f)==cfg["split"][s]
                    y=np.array([[m*v+c*w,c*v+n*w] for (m,n,c),(v,w) in zip(f,u)])
                    close(y,a[s+"_y"])
                    z=np.array([[(m+2*c+n)/2,(m-n)/2,(m-n)/2,(m-2*c+n)/2] for m,n,c in f])
                    # H columns 1 and 2 have identical values only because reciprocal entries match.
                    close(x[:,:4],z+noise);close(x[:,4:],a[s+"_nuisance"])
                    if s in ("new_test","new_shift"):assert np.all((f[:,:2]>=1)&(f[:,:2]<1.35))
                    elif s=="value_shift":assert np.all((f[:,:2]>=1.5)&(f[:,:2]<1.8))
                    else:
                        assert np.all((f[:,:2]>=.45)&(f[:,:2]<1.35)) and not np.any((f[:,0]>=1)&(f[:,1]>=1))
                    if s.startswith("new"):
                        lo,hi=(.7,.9) if s=="new_shift" else (.2,.6)
                        assert np.all((np.abs(f[:,2])>=lo)&(np.abs(f[:,2])<hi))
                    else:assert np.all(f[:,2]==0)
                    for ident in np.column_stack((f,u)):
                        key=ident.tobytes();assert key not in allids;allids.add(key)
                W=a["W"];P=a["P"];X=D(a["old_train_x"],a["old_train_u"])
                normal(X,a["old_train_y"],W)
                close(P.T@P,np.eye(2))
                A=W[2:].reshape(2,6,2).transpose(1,0,2).reshape(6,4)
                _,U=np.linalg.eigh(A@A.T);close(P@P.T,U[:,-2:]@U[:,-2:].T)
                for b in cfg["budgets"]:
                    xx=np.vstack((a["new_train_x"][:b],a["old_train_x"][:b]))
                    uu=np.vstack((a["new_train_u"][:b],a["old_train_u"][:b]))
                    yy=np.vstack((a["new_train_y"][:b],a["old_train_y"][:b]))
                    full=D(xx,uu);res=yy-full@W
                    normal(full,res,a[f"C{b}"]);normal(D(xx@P,uu),res,a[f"L{b}"])
                    for s in ("old_test","new_test","new_shift","value_shift"):
                        x=a[s+"_x"];u=a[s+"_u"];y=a[s+"_y"];base=D(x,u)@W
                        for arm,pr in (("frozen",base),("limited",base+D(x@P,u)@a[f"L{b}"]),
                                      ("continual",base+D(x,u)@a[f"C{b}"]),("oracle",y)):
                            close(pr,a[f"{s}_{b}_{arm}"])
                            mse=sum(float(v*v) for v in (pr-y).ravel())/y.size
                            close(mse,summary["phases"][phase]["seed_metrics"][str(seed)][f"{s}/{b}/{arm}"])
                if phase=="confirm":
                    m=summary["phases"][phase]["seed_metrics"][str(seed)]
                    rows.append([.9*m["new_test/128/frozen"]-m["new_test/128/continual"],
                                 .001+m["old_test/128/frozen"]-m["old_test/128/continual"]])
    rows=np.array(rows);inds=np.random.default_rng(7399).integers(20,size=(10000,20))
    for j,c in enumerate(summary["contrasts"]):
        z=rows[:,j];pos=int(sum(z>0));n=int(sum(z!=0))
        close(np.mean(z),c["mean"]);close(np.median(z),c["median"])
        close(np.quantile(np.mean(z[inds],axis=1),[.025,.975]),c["ci"])
        close(sum(math.comb(n,k) for k in range(pos,n+1))/2**n,c["p"])
        assert pos==c["positive"]
    p=[c["p"] for c in summary["contrasts"]];order=sorted(range(2),key=p.__getitem__)
    adj=[0.,0.];prev=0.
    for rank,j in enumerate(order):prev=max(prev,min(1.,p[j]*(2-rank)));adj[j]=prev
    for j,c in enumerate(summary["contrasts"]):
        close(adj[j],c["holm"]);assert c["supported"]==(c["median"]>0 and c["ci"][0]>0 and adj[j]<.05)
    assert summary["outcome"]==("SUPPORTED_BOUNDED" if all(c["supported"] for c in summary["contrasts"]) else "NOT_SUPPORTED")
    result={"checks":checks,"max_absolute_error":worst,"unique_latent_action_identities":len(allids),"seeds":25,"inference":"PASS","status":"PASS"}
    (out/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print("O3_VERIFY",json.dumps(result),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);check(p.parse_args().out)
