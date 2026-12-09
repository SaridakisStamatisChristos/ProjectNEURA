"""O0 deterministic procedural grounded world; no learned labels in observations."""
import argparse,hashlib,json,math
from collections import Counter
from dataclasses import dataclass,replace
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent
CFG=json.loads((ROOT/"o0_protocol.json").read_text())
G=CFG["generator"];LAT=CFG["latent"];R=CFG["render"]
PALETTE=np.array(R["palette"],dtype=np.uint8)
P=32;DT=.5
Y,X=np.mgrid[:P,:P]
@dataclass(frozen=True)
class World:
    initial:np.ndarray
    factors:np.ndarray
    classes:np.ndarray
    actions:np.ndarray
    query:np.ndarray
    nuisance:np.ndarray
    backgrounds:np.ndarray

def transition(state,action,factors):
    m,d,p=factors.T
    v=state[:,2:]*(1-d[:,None])+action[:,:2]/m[:,None]
    v[:,0]+=p*action[:,2]
    return np.concatenate((state[:,:2]+DT*v,v),axis=1)
def trajectory(w):
    s=[w.initial.copy()]
    for a in w.actions:s.append(transition(s[-1],a,w.factors))
    return np.asarray(s),transition(s[-1],w.query,w.factors)
def reward(w,state,action,prediction):
    return -float(np.mean((transition(state,action,w.factors)-prediction)**2))
def affordances(state,next_state):
    delta=next_state[:,:2]-state[:,:2]
    return np.concatenate(([int(np.argmax(np.linalg.norm(delta,axis=1)))],(delta[:,0]>0).astype(int),[int(np.sign(delta[0,0])==np.sign(delta[1,0]))])).astype(np.int64)
def raster(state,nuisance,bg):
    # Renderer receives state and nuisance only, never hidden factors/classes.
    base=np.array([13+7*bg,18+5*bg,25+3*bg],dtype=np.uint8)
    stripe=((X+2*Y+bg)%7==0).astype(np.uint8)*7
    image=np.broadcast_to(base,(P,P,3)).copy()+stripe[:,:,None]
    for s,(color,shape,rad) in zip(state,nuisance):
        cx=int(np.rint((s[0]+1)*(P-1)/2));cy=int(np.rint((s[1]+1)*(P-1)/2))
        dx=X-cx;dy=Y-cy;ax=np.abs(dx);ay=np.abs(dy)
        if shape==0:mask=dx*dx+dy*dy<=rad*rad
        elif shape==1:mask=(ax<=rad)&(ay<=rad)
        elif shape==2:mask=ax+ay<=rad
        elif shape==3:mask=((ax<=1)&(ay<=rad))|((ay<=1)&(ax<=rad))
        elif shape==4:mask=(dx*dx+dy*dy<=rad*rad)&(dx*dx+dy*dy>=(rad-1)**2)
        elif shape==5:mask=(dy>=-rad)&(dy<=rad)&(2*ax<=dy+rad)
        else:raise ValueError(shape)
        image[mask]=PALETTE[color]
        image[(dx==0)&(dy==0)]=[245,245,245]
    return image
def intervene(w,obj,factor):
    if not (0<=obj<3 and 0<=factor<3):raise ValueError("invalid intervention")
    a=w.factors.copy();cl=w.classes.copy()
    if factor<2:
        cl[obj,factor]=1-cl[obj,factor]
        interval=LAT["mass_normal" if factor==0 else "drag_normal"][cl[obj,factor]]
        a[obj,factor]=sum(interval)/2
    else:a[obj,factor]=-a[obj,factor]
    return replace(w,factors=a,classes=cl)
def draw(rng,split,i):
    combo=np.array(LAT["train_combinations"]);cl=combo[rng.integers(len(combo),size=3)].copy()
    if split in ("composition","combined"):cl[i%3]=[1,1]
    ex=split in ("extrapolation","combined");suffix="extrapolation" if ex else "normal"
    factors=np.empty((3,3),dtype=np.float64)
    for j in range(3):
        factors[j,0]=rng.uniform(*LAT["mass_"+suffix][cl[j,0]])
        factors[j,1]=rng.uniform(*LAT["drag_"+suffix][cl[j,1]])
        factors[j,2]=rng.choice([-1,1])
    s=np.empty((3,4),dtype=np.float64);s[:,0]=rng.uniform(-.25,.25,3);s[:,1]=np.array([-.55,0,.55])+rng.uniform(-.04,.04,3);s[:,2:]=rng.uniform(-.02,.02,(3,2))
    act=np.zeros((3,3,3),dtype=np.float64);act[0,:,0]=rng.choice([-1,1],size=3)*rng.uniform(.08,.14,3);act[0,:,1]=rng.uniform(-.025,.025,3)
    act[2,:,2]=rng.choice([-1,1],size=3)*rng.uniform(.08,.13,3)
    query=np.column_stack((rng.uniform(-.14,.14,3),rng.uniform(-.04,.04,3),rng.uniform(-.12,.12,3)))
    shifted=split in ("appearance","combined");n=np.empty((2,3,3),dtype=np.int64)
    n[:,:,0]=rng.integers(6 if shifted else 0,12 if shifted else 6,size=(2,3));n[:,:,1]=rng.integers(3 if shifted else 0,6 if shifted else 3,size=(2,3));n[:,:,2]=rng.integers(2,4,size=(2,3))
    bg=rng.integers(2 if shifted else 0,4 if shifted else 2,size=2)
    return World(s,factors,cl,act,query,n,bg)
def in_bounds(w):
    s,n=trajectory(w);return np.max(np.abs(s[:,:,:2]))<=G["position_bound"] and np.max(np.abs(n[:,:2]))<=G["position_bound"]
def build():
    rng=np.random.default_rng(G["seed"]);worlds=[];records=[];pairs=[];rejected=Counter()
    for split,count in G["counts"].items():
        if split=="intervention_counterfactual":continue
        for i in range(count):
            for attempt in range(G["max_attempts_per_scene"]):
                w=draw(rng,split,i);cf=intervene(w,i%3,(i//3)%3) if split=="intervention_base" else None
                if in_bounds(w) and (cf is None or in_bounds(cf)):break
                rejected[split]+=1
            else:raise RuntimeError("position bound rejection quota exhausted")
            idx=len(worlds);worlds.append(w);records.append({"index":idx,"split":split,"ordinal":i,"target":i%3 if split in ("composition","combined","intervention_base") else None})
            if cf is not None:pairs.append((idx,i,cf))
    pairmeta=[]
    for base,i,cf in pairs:
        idx=len(worlds);worlds.append(cf);records.append({"index":idx,"split":"intervention_counterfactual","ordinal":i,"target":i%3})
        pairmeta.append({"base":base,"counterfactual":idx,"object":i%3,"factor":(i//3)%3})
    n=len(worlds);obs={"pixels":np.empty((n,2,4,P,P,3),dtype=np.uint8),"kinematics":np.empty((n,4,3,4),dtype=np.float64),"actions":np.empty((n,3,3,3),dtype=np.float64),"query_actions":np.empty((n,3,3),dtype=np.float64)}
    outcomes={"query_kinematics":np.empty((n,3,4),dtype=np.float64),"query_pixels":np.empty((n,2,P,P,3),dtype=np.uint8),"affordance_outcomes":np.empty((n,5),dtype=np.int64)}
    truth={"factors":np.empty((n,3,3),dtype=np.float64),"classes":np.empty((n,3,2),dtype=np.int64),"nuisance":np.empty((n,2,3,3),dtype=np.int64),"backgrounds":np.empty((n,2),dtype=np.int64)}
    for i,w in enumerate(worlds):
        s,t=trajectory(w);obs["kinematics"][i]=s;obs["actions"][i]=w.actions;obs["query_actions"][i]=w.query
        outcomes["query_kinematics"][i]=t;outcomes["affordance_outcomes"][i]=affordances(s[-1],t)
        assert reward(w,s[-1],w.query,t)==0.
        for v in range(2):
            for j in range(4):obs["pixels"][i,v,j]=raster(s[j],w.nuisance[v],w.backgrounds[v])
            outcomes["query_pixels"][i,v]=raster(t,w.nuisance[v],w.backgrounds[v])
        for k in truth:truth[k][i]=getattr(w,k)
    return obs,outcomes,truth,{"schema":1,"seed":G["seed"],"records":records,"pairs":pairmeta,"rejected_bounds":dict(rejected),"input_keys":list(obs),"outcome_keys":list(outcomes),"observer_only_keys":list(truth)}
def hash_array(a):
    return hashlib.sha256(a.dtype.str.encode()+json.dumps(list(a.shape),separators=(",",":")).encode()+a.tobytes(order="C")).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    data=build();other=build()
    assert data[3]==other[3] and all(np.array_equal(x[k],y[k]) for x,y in zip(data[:3],other[:3]) for k in x)
    names=("observations","outcomes","observer_truth")
    hashes={}
    for name,d in zip(names,data[:3]):
        np.savez_compressed(a.out/(name+".npz"),**d);hashes[name]={k:hash_array(v) for k,v in d.items()}
    dump(a.out/"metadata.json",data[3])
    result={"schema":1,"scenes":len(data[3]["records"]),"pairs":len(data[3]["pairs"]),"split_counts":dict(Counter(r["split"] for r in data[3]["records"])),"logical_array_sha256":hashes,"rejected_bounds":data[3]["rejected_bounds"],"deterministic_regeneration":True}
    dump(a.out/"generation_summary.json",result);print("O0_GENERATE "+json.dumps(result,allow_nan=False),flush=True)
if __name__=="__main__":main()
