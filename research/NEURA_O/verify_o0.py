"""Independent O0 scalar dynamics, rasterization, causal and nuisance audits.
No import of production simulator."""
import argparse,json,hashlib,math
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent;CFG=json.loads((ROOT/"o0_protocol.json").read_text());LAT=CFG["latent"]
def hash_array(a):return hashlib.sha256(a.dtype.str.encode()+json.dumps(list(a.shape),separators=(",",":")).encode()+a.tobytes(order="C")).hexdigest()
def scalar(state,action,factors):
    result=[]
    for (x,y,vx,vy),(fx,fy,field),(mass,drag,polarity) in zip(state,action,factors):
        u=(1-float(drag))*float(vx)+float(fx)/float(mass)+float(polarity)*float(field)
        v=(1-float(drag))*float(vy)+float(fy)/float(mass)
        result.append([float(x)+.5*u,float(y)+.5*v,u,v])
    return np.array(result)
def pixel_reference(s,nuis,bg):
    # Bounded object-local loops; independently formulate each shape predicate.
    im=np.empty((32,32,3),dtype=np.uint8)
    bg=int(bg);im[:]=[13+7*bg,18+5*bg,25+3*bg]
    for y in range(32):
        for x in range((-2*y-bg)%7,32,7):im[y,x]+=7
    for row,(col,shape,r) in zip(s,nuis):
        cx=round((float(row[0])+1)*15.5);cy=round((float(row[1])+1)*15.5);r=int(r);shape=int(shape)
        for y in range(max(0,cy-r),min(32,cy+r+1)):
            for x in range(max(0,cx-r),min(32,cx+r+1)):
                dx=x-cx;dy=y-cy;d=dx**2+dy**2
                if shape==0:ok=d<=r**2
                elif shape==1:ok=True
                elif shape==2:ok=abs(dx)+abs(dy)<=r
                elif shape==3:ok=abs(dx)<=1 or abs(dy)<=1
                elif shape==4:ok=(r-1)**2<=d<=r**2
                elif shape==5:ok=abs(dx)<=(dy+r)/2
                else:raise AssertionError(shape)
                if ok:im[y,x]=CFG["render"]["palette"][col]
        if 0<=cx<32 and 0<=cy<32:im[cy,cx]=[245,245,245]
    return im
def mi(x,y):
    n=len(x);a=Counter(map(int,x));b=Counter(map(int,y));c=Counter(zip(map(int,x),map(int,y)))
    return sum(v/n*math.log2(v*n/(a[i]*b[j])) for (i,j),v in c.items())
def inside(x,b):return b[0]<=x<=b[1]
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();root=a.out
    o=dict(np.load(root/"observations.npz",allow_pickle=False));u=dict(np.load(root/"outcomes.npz",allow_pickle=False));t=dict(np.load(root/"observer_truth.npz",allow_pickle=False));meta=json.loads((root/"metadata.json").read_text());gen=json.loads((root/"generation_summary.json").read_text());records=meta["records"]
    assert set(o)=={"pixels","kinematics","actions","query_actions"} and set(u)=={"query_kinematics","query_pixels","affordance_outcomes"} and set(t)=={"factors","classes","nuisance","backgrounds"}
    assert all(not set(o)&set(d) for d in (u,t))
    assert len(records)==1408 and [r["index"] for r in records]==list(range(1408)) and Counter(r["split"] for r in records)==CFG["generator"]["counts"]
    assert o["pixels"].shape==(1408,2,4,32,32,3) and o["pixels"].dtype==np.uint8
    for k,d in (("observations",o),("outcomes",u),("observer_truth",t)):
        assert {n:hash_array(v) for n,v in d.items()}==gen["logical_array_sha256"][k]
    factors=t["factors"];classes=t["classes"];nu=t["nuisance"];bg=t["backgrounds"];kin=o["kinematics"];ac=o["actions"];qa=o["query_actions"];nexts=u["query_kinematics"]
    assert factors.shape==(1408,3,3) and classes.shape==(1408,3,2) and nu.shape==(1408,2,3,3) and bg.shape==(1408,2)
    assert np.isfinite(kin).all() and np.isfinite(factors).all() and np.max(np.abs(kin[:,:,:,:2]))<=.95 and np.max(np.abs(nexts[:,:,:2]))<=.95
    assert len({hash_array(x) for x in factors})==1408
    states=frames=reward_checks=0;maxerr=0.
    for i,r in enumerate(records):
        s=r["split"];ex=s in ("extrapolation","combined");shift=s in ("appearance","combined");suffix="extrapolation" if ex else "normal"
        assert np.all(np.isin(factors[i,:,2],[-1,1]))
        for j in range(3):
            c=tuple(classes[i,j]);assert c in ((0,0),(0,1),(1,0),(1,1))
            for z,k in enumerate(("mass","drag")):assert inside(factors[i,j,z],LAT[k+"_"+suffix][c[z]])
            if s!="intervention_counterfactual":
                assert (c==(1,1))==(s in ("composition","combined") and j==r["target"])
        assert np.all((nu[i,:,:,0]>= (6 if shift else 0))&(nu[i,:,:,0]<(12 if shift else 6))) and np.all((nu[i,:,:,1]>=(3 if shift else 0))&(nu[i,:,:,1]<(6 if shift else 3)))
        assert np.all(np.isin(nu[i,:,:,2],[2,3])) and np.all(np.isin(bg[i],[2,3] if shift else [0,1]))
        assert np.allclose(ac[i,1],0,rtol=0,atol=0) and np.allclose(ac[i,0,:,2],0,rtol=0,atol=0) and np.allclose(ac[i,2,:,:2],0,rtol=0,atol=0)
        cur=kin[i,0].copy()
        for step,act in enumerate([*ac[i],qa[i]]):
            cur=scalar(cur,act,factors[i]);expected=kin[i,step+1] if step<3 else nexts[i];err=float(np.max(np.abs(cur-expected)));maxerr=max(maxerr,err);assert err<=1e-12;states+=12
        diff=cur[:,:2]-kin[i,-1,:,:2];afo=[max(range(3),key=lambda j:float(diff[j]@diff[j])),*[int(d>0) for d in diff[:,0]],int(np.sign(diff[0,0])==np.sign(diff[1,0]))]
        assert afo==u["affordance_outcomes"][i].tolist();reward_checks+=1
        for view in range(2):
            for step in range(4):
                assert np.array_equal(pixel_reference(kin[i,step],nu[i,view],bg[i,view]),o["pixels"][i,view,step]);frames+=1
            assert np.array_equal(pixel_reference(cur,nu[i,view],bg[i,view]),u["query_pixels"][i,view]);frames+=1
    used=set()
    for p in meta["pairs"]:
        b,c,j,f=p["base"],p["counterfactual"],p["object"],p["factor"]
        assert b not in used and c not in used and records[b]["split"]=="intervention_base" and records[c]["split"]=="intervention_counterfactual";used.update((b,c))
        assert np.argwhere(factors[b]!=factors[c]).tolist()==[[j,f]]
        assert np.array_equal(kin[b,0],kin[c,0]) and np.array_equal(ac[b],ac[c]) and np.array_equal(qa[b],qa[c]) and np.array_equal(nu[b],nu[c]) and np.array_equal(bg[b],bg[c])
        assert np.array_equal(o["pixels"][b,:,0],o["pixels"][c,:,0])
        others=[x for x in range(3) if x!=j];assert np.array_equal(kin[b,:,others],kin[c,:,others]) and np.array_equal(nexts[b,others],nexts[c,others])
        assert not np.array_equal(kin[b,:,j],kin[c,:,j]) or not np.array_equal(nexts[b,j],nexts[c,j])
        if f<2:
            assert np.argwhere(classes[b]!=classes[c]).tolist()==[[j,f]] and classes[c,j,f]==1-classes[b,j,f]
            k=("mass","drag")[f];assert factors[c,j,f]==sum(LAT[k+"_normal"][classes[c,j,f]])/2
        else:assert np.array_equal(classes[b],classes[c]) and factors[c,j,2]==-factors[b,j,2]
    assert len(used)==256 and len(meta["pairs"])==128
    tr=[r["index"] for r in records if r["split"]=="train"];lab={"mass_class":classes[tr,:,0].reshape(-1),"drag_class":classes[tr,:,1].reshape(-1),"polarity":factors[tr,:,2].reshape(-1)}
    mis={}
    for view in range(2):
        feats={k:nu[tr,view,:,j].reshape(-1) for j,k in enumerate(("color","shape","radius"))};feats["background"]=np.repeat(bg[tr,view],3)
        for k,x in feats.items():
            for n,y in lab.items():mis[f"view{view}:{k}:{n}"]=mi(x,y)
    cor={}
    for j,k in enumerate(("x","y","vx","vy")):
        for i,n in enumerate(("mass","drag","polarity")):cor[k+":"+n]=float(np.corrcoef(kin[tr,0,:,j].reshape(-1),factors[tr,:,i].reshape(-1))[0,1])
    mx=max(mis.values());mc=max(abs(x) for x in cor.values());assert mx<.03 and mc<.12,(mx,mc)
    result={"result":"PASS","scenes":len(records),"state_coordinate_checks":states,"max_dynamics_error":maxerr,"raster_frames_exact":frames,"affordance_checks":reward_checks,"causal_pairs":len(meta["pairs"]),"unique_latent_states":len(records),"split_counts":gen["split_counts"],"max_train_nuisance_mutual_information_bits":mx,"max_abs_initial_kinematics_latent_correlation":mc,"nuisance_mutual_information":mis,"initial_kinematics_correlations":cor,"observation_keys":list(o),"observer_only_keys":list(t),"scope":"Independent scalar transition and independent object-local raster oracle; no learning; finite empirical nuisance audit, no security sandbox."}
    (root/"verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");print("O0_VERIFY "+json.dumps(result,allow_nan=False),flush=True)
if __name__=="__main__":main()
