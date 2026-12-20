"""Train-only statistical observers. No agent retraining or test-dependent model selection."""
import argparse,gzip,hashlib,json,math,random,itertools
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).parent
CFG=json.loads((ROOT/"n4_protocol.json").read_text())
A=8;L=8;SM=.5
LEARNED=("recurrent","attention","tree")
HELD=("composition","shape","depth4","depth5")
GM=("uniform","position","markov1","markov2","selected_markov","whole_message_memory","shuffled_selected_markov")
SEM=("position_naive_bayes","nearest_hamming_memory","shuffled_target_naive_bayes","no_channel_prior")
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
def read(p):
    with gzip.open(p,"rt") as f:return [json.loads(s) for s in f]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def find(root,name):
    f=list(root.rglob(name));assert len(f)==1,(name,len(f));return f[0]
def gamma(n):assert n>=0;return 2*(n+1).bit_length()-1
def cost_count(c):
    n=int(c.sum());return gamma(n)+(math.comb(n+7,7)-1).bit_length()
def ctx(x,j,k):
    out=np.zeros(len(x),dtype=np.int64)
    for t in range(max(0,j-k),j):out=out*A+x[:,t]
    return out
def fit_g(x,k):
    tabs=[]
    for j in range(L):
        tab=np.zeros((A**min(k,j),A),dtype=np.int64);np.add.at(tab,(ctx(x,j,k),x[:,j]),1);tabs.append(tab)
    assert all(t.sum()==len(x) for t in tabs)
    return tabs
def g_bits(x,tabs,k):
    b=np.zeros(len(x))
    for j,t in enumerate(tabs):
        c=ctx(x,j,k);p=(t[c,x[:,j]]+SM)/(t[c].sum(1)+A*SM);assert np.all((p>0)&(p<=1));b-=np.log2(p)
    return b
def select(x,seed):
    idx=list(range(len(x)));random.Random(seed*100+41).shuffle(idx);n=4*len(idx)//5
    scores=[float(g_bits(x[idx[n:]],fit_g(x[idx[:n]],k),k).mean()) for k in (1,2)]
    k=1 if scores[0]<=scores[1] else 2
    return k,scores,idx[:n],idx[n:]
def grammar(x,queries,seed):
    assert x.shape==(380,8);sh=x.copy();rng=random.Random(seed*100+42)
    for j in range(L):
        ix=list(range(len(x)));rng.shuffle(ix);sh[:,j]=x[ix,j]
        assert np.array_equal(np.bincount(sh[:,j],minlength=A),np.bincount(x[:,j],minlength=A))
    k,sel,ix,iv=select(x,seed);sk,ssel,_,_=select(sh,seed)
    t0,t1,t2=[fit_g(x,k) for k in range(3)];st=fit_g(sh,sk)
    c=Counter(map(tuple,x.tolist()))
    bits={"uniform":np.full(len(queries),24.),"position":g_bits(queries,t0,0),"markov1":g_bits(queries,t1,1),"markov2":g_bits(queries,t2,2),"selected_markov":g_bits(queries,(t1,t2)[k-1],k),"whole_message_memory":-np.log2(np.asarray([(c[tuple(q)]+A**-L)/(len(x)+1) for q in queries])),"shuffled_selected_markov":g_bits(queries,st,sk)}
    cost=lambda ts:3+sum(cost_count(v) for t in ts for v in t)
    costs={"uniform":3,"position":cost(t0),"markov1":cost(t1),"markov2":cost(t2),"selected_markov":cost((t1,t2)[k-1])+1,"whole_message_memory":3+gamma(len(x))+len(x)*24,"shuffled_selected_markov":cost(st)+1}
    mi=[];rules=[]
    for j in range(1,L):
        z=t1[j];p=z/z.sum();a=p.sum(1);b=p.sum(0);mask=p>0
        den=a[:,None]*b[None,:];mi.append(float(np.sum(p[mask]*np.log2(p[mask]/den[mask]))/3))
        ix2=np.unravel_index(np.argmax(z),z.shape);rules.append({"position":j,"previous_symbol":int(ix2[0]),"next_symbol":int(ix2[1]),"support":int(z[ix2]),"conditional_probability":float((z[ix2]+SM)/(z[ix2[0]].sum()+A*SM))})
    report={"selected_order":k,"shuffled_selected_order":sk,"selection_bits":sel,"shuffled_selection_bits":ssel,"selection_train_indices":ix,"selection_validation_indices":iv,"cost_bits":costs,"mi_profile":mi,"rules":rules,"train_messages":len(x)}
    return bits,report,sh
def truth(rows):
    return np.array([0 if r["type"]=="I" else 1 for r in rows],dtype=np.int64),np.array([list(bytes.fromhex(r["denotation"])) for r in rows],dtype=np.int64)
def fit_nb(x,kinds,vals,queries):
    # Independent categorical likelihoods for type, then each assignment coordinate.
    n=len(queries);W=x.shape[1];types=[];coord=[]
    for k in (0,1):
        mask=kinds==k;xx=x[mask];yy=vals[mask];nk=len(xx);K=3-k
        t=np.full(n,math.log((nk+SM)/(len(x)+2*SM)))
        for j in range(W):
            counts=np.bincount(xx[:,j],minlength=A);t+=np.log((counts[queries[:,j]]+SM)/(nk+A*SM))
        types.append(t)
        one=np.eye(K,dtype=np.int64)[yy];cnt=one.sum(0)
        z=np.broadcast_to(np.log((cnt+SM)/(nk+K*SM)),(n,108,K)).copy()
        for j in range(W):
            tab=np.einsum("nck,ns->cks",one,np.eye(A,dtype=np.int64)[xx[:,j]],optimize=True)
            probs=(tab+SM)/(cnt[:,:,None]+A*SM)
            z+=np.log(np.moveaxis(probs[:,:,queries[:,j]],-1,0))
        coord.append(z.argmax(2))
    t=np.stack(types,1).argmax(1);v=np.where(t[:,None]==0,coord[0],coord[1])
    return t,v
def memory(x,kinds,vals,q):
    inds=[]
    for i in range(0,len(q),128):inds.extend((q[i:i+128,None,:]!=x[None,:,:]).sum(2).argmin(1).tolist())
    return kinds[inds],vals[inds]
def sem_models(x,k,v,q,seed):
    idx=list(range(len(x)));random.Random(seed*100+43).shuffle(idx)
    return {"position_naive_bayes":fit_nb(x,k,v,q),"nearest_hamming_memory":memory(x,k,v,q),"shuffled_target_naive_bayes":fit_nb(x,k[idx],v[idx],q),"no_channel_prior":fit_nb(x[:,:0],k,v,q[:,:0])}
def sem_score(t,v,k,y):
    correct=t==k;agree=(v==y).mean(1)*correct;exact=(v==y).all(1)&correct
    return {"n":len(t),"typed_exact":float(exact.mean()),"exact_count":int(exact.sum()),"semantic_agreement":float(agree.mean()),"type_accuracy":float(correct.mean())}
def n0_load(path):
    assert sha(path)==CFG["sources"]["n0_dataset_sha256"]
    d=json.loads(path.read_text());return d["records"]+d["aliases"]
def n3_load(path):
    assert sha(path)==CFG["sources"]["n3_dataset_sha256"]
    return json.loads(path.read_text())
def load_case(seed,arm,n2,n3):
    stem=f"{seed}_{arm}";p=find(n2,stem+"_eval.jsonl.gz");ev=read(p);ev3=read(find(n3,stem+"_eval.jsonl.gz"))
    assert [r[0] for r in ev]==list(range(810)) and [r[0] for r in ev3]==list(range(192))
    ins=read(find(n2,stem+"_interventions.jsonl.gz"))
    er=[read(find(n2,stem+f"_erase_{j}.jsonl.gz")) for j in range(8)] if arm!="no_channel" else []
    return ev,ev3,ins,er
def plan(rows,data3,ev,ev3,ins,er,arm):
    rowall=rows+data3["records"];wires=[tuple(e[1]) for e in ev]+[tuple(e[1]) for e in ev3]
    assert all(len(q)==(0 if arm=="no_channel" else 8) and all(type(s)==int and 0<=s<8 for s in q) for q in wires)
    groups={g:[i for i,r in enumerate(rows) if r["split"]==g] for g in ("train","dev",*HELD,"alias_diagnostic")}
    groups["heldout"]=[i for i,r in enumerate(rows) if r["split"] in HELD];groups["N3"]=list(range(810,1002))
    held=groups["heldout"];expected=[i for g in HELD for i in groups[g]]
    assert len(held)==320 and len(groups["train"])==380
    tests={}
    if arm!="no_channel":
        assert [x[0] for x in ins]==expected and len(er)==8
        tests["donor"]=[]
        for i,d,variants,_ in ins:
            assert rows[i]["split"]==rows[d]["split"] and variants[0]==ev[d][1] and len(variants)==9
            pos=len(wires);wires.append(tuple(variants[0]));tests["donor"].append((pos,i,d))
            for j,w in enumerate(variants[1:]):
                assert w[j]==(ev[i][1][j]+1)%8 and all(w[k]==ev[i][1][k] for k in range(8) if k!=j)
                pos=len(wires);wires.append(tuple(w));tests.setdefault("perturb_"+str(j),[]).append((pos,i,i))
        for j,es in enumerate(er):
            assert [x[0] for x in es]==held
            for i,w,_ in es:
                assert w[j]==0 and all(w[k]==ev[i][1][k] for k in range(8) if k!=j)
                pos=len(wires);wires.append(tuple(w));tests.setdefault("erase_"+str(j),[]).append((pos,i,i))
    else:assert ins==[] and er==[]
    unique=sorted(set(wires));idx={w:i for i,w in enumerate(unique)};mapping=np.array([idx[w] for w in wires])
    return rowall,groups,tests,np.asarray(unique,dtype=np.int64).reshape(len(unique),0 if arm=="no_channel" else 8),mapping
def reports(rowall,groups,tests,queries,mapping,bits,costs,preds,data3):
    k,v=truth(rowall);out={}
    for g,ix in groups.items():
        qi=mapping[ix];n=len(ix)
        gr={a:{"bits_per_message":float(b[qi].mean()),"self_contained_bits_per_message":float(b[qi].mean()+costs[a]/n)} for a,b in bits.items()}
        se={a:sem_score(t[qi],y[qi],k[ix],v[ix]) for a,(t,y) in preds.items()}
        out[g]={"n":n,"grammar":gr,"semantic":se}
    iv={}
    for g,records in tests.items():
        pos,i,d=np.array(records).T;qi=mapping[pos]
        iv[g]={a:{"target":sem_score(t[qi],y[qi],k[i],v[i]),"donor":sem_score(t[qi],y[qi],k[d],v[d])} for a,(t,y) in preds.items()}
    pairs={}
    for family in ("scope_reversal","role_swap"):
        ps=[p for p in data3["pairs"] if p["family"]==family];i,j=np.array([p["indices"] for p in ps]).T+810
        ai,aj=mapping[i],mapping[j]
        pairs[family]={"pairs":len(ps),"distinct_messages":int((ai!=aj).sum()),"joint_exact":{a:int(((t[ai]==k[i])&(t[aj]==k[j])&(y[ai]==v[i]).all(1)&(y[aj]==v[j]).all(1)).sum()) for a,(t,y) in preds.items()}}
    return out,iv,pairs
def case(seed,arm,n2,n3,n0rows,data3,out):
    ev,ev3,ins,er=load_case(seed,arm,n2,n3)
    rows,groups,tests,queries,mapping=plan(n0rows,data3,ev,ev3,ins,er,arm);tr=groups["train"]
    x=queries[mapping[tr]];k,v=truth([rows[i] for i in tr])
    assert len(x)==380
    if arm=="no_channel":bits={};gr=None;costs={}
    else:bits,gr,_=grammar(x,queries,seed);costs=gr["cost_bits"]
    preds=sem_models(x,k,v,queries,seed)
    metrics,inter,pairs=reports(rows,groups,tests,queries,mapping,bits,costs,preds,data3)
    stem=f"{seed}_{arm}";out.mkdir(parents=True,exist_ok=True)
    raw={"queries":queries.tolist(),"mapping":mapping.tolist(),"grammar_bits":{k:v.tolist() for k,v in bits.items()},"semantic":{a:{"type":t.tolist(),"denotation":[bytes(row).hex() for row in y.astype(np.uint8)]} for a,(t,y) in preds.items()}}
    with gzip.open(out/(stem+"_predictions.json.gz"),"wt") as f:json.dump(raw,f,separators=(",",":"),allow_nan=False)
    summary={"seed":seed,"arm":arm,"train_count":len(tr),"unique_queries":len(queries),"query_events":len(mapping),"grammar_fit":gr,"metrics":metrics,"interventions":inter,"pairs":pairs,"raw_sha256":sha(out/(stem+"_predictions.json.gz")),"no_test_fit":True}
    dump(out/(stem+"_case.json"),summary)
    print("N4_CASE "+json.dumps({"seed":seed,"arm":arm,"unique_queries":len(queries),"query_events":len(mapping),"primary":metrics["heldout"]},allow_nan=False),flush=True)
def exact_signflip(d):
    x=np.array([0],dtype=np.int64)
    for v in d:x=np.concatenate([x+v,x-v])
    return float((np.abs(x)>=abs(sum(d))).mean())
def ranks(v):
    x=np.asarray(v);return np.array([(x<a).sum()+((x==a).sum()-1)/2 for a in x])
def infer(cases):
    seeds=CFG["seeds"];arms=CFG["arms"];lookup={(c["seed"],c["arm"]):c for c in cases}
    assert len(cases)==120 and set(lookup)==set(itertools.product(seeds,arms))
    rng=np.random.default_rng(CFG["primary"]["bootstrap_seed"]);tests=[]
    for a in LEARNED:
        cs=[lookup[s,a] for s in seeds]
        gr=[c["metrics"]["heldout"]["grammar"] for c in cs];se=[c["metrics"]["heldout"]["semantic"] for c in cs]
        g=[min(v[b]["bits_per_message"] for b in ("position","whole_message_memory","shuffled_selected_markov"))-v["selected_markov"]["bits_per_message"] for v in gr]
        gc=[min(v[b]["self_contained_bits_per_message"] for b in ("position","whole_message_memory","shuffled_selected_markov"))-v["selected_markov"]["self_contained_bits_per_message"] for v in gr]
        d=[v["position_naive_bayes"]["exact_count"]-max(v[b]["exact_count"] for b in SEM[1:]) for v in se]
        for kind,values,integer in (("grammar",g,[round(v*1e6) for v in g]),("semantic",np.asarray(d)/320,d)):
            x=np.asarray(values);boot=x[rng.integers(len(seeds),size=(10000,len(seeds)))].mean(1)
            t={"arm":a,"metric":kind,"delta":float(x.mean()),"ci95":np.quantile(boot,[.025,.975]).tolist(),"p":exact_signflip(integer),"seed_differences":x.tolist()}
            if kind=="grammar":t["mean_cost_inclusive_delta"]=float(np.mean(gc))
            tests.append(t)
    for kind in ("grammar","semantic"):
        prev=0
        for j,t in enumerate(sorted((t for t in tests if t["metric"]==kind),key=lambda t:t["p"])):
            prev=max(prev,min(1.,t["p"]*(3-j)));t["holm_p"]=prev
            t["supported_numeric"]=bool(t["delta"]>=(.25 if kind=="grammar" else .05) and t["ci95"][0]>0 and t["holm_p"]<.05 and (kind!="grammar" or t["mean_cost_inclusive_delta"]>0))
    stats={}
    for a in arms:
        cs=[lookup[s,a] for s in seeds]
        groups={}
        for g in cs[0]["metrics"]:
            groups[g]={"grammar":{b:{k:float(np.mean([c["metrics"][g]["grammar"][b][k] for c in cs])) for k in ("bits_per_message","self_contained_bits_per_message")} for b in cs[0]["metrics"][g]["grammar"]},"semantic":{b:{k:float(np.mean([c["metrics"][g]["semantic"][b][k] for c in cs])) for k in ("typed_exact","semantic_agreement","type_accuracy")} for b in SEM}}
        profiles=[ranks(c["grammar_fit"]["mi_profile"]) for c in cs if c["grammar_fit"] is not None];valid=[v for v in profiles if v.std()>0]
        cor=[float(np.corrcoef(x,y)[0,1]) for x,y in itertools.combinations(valid,2)]
        iv={g:{b:{side:{k:float(np.mean([c["interventions"][g][b][side][k] for c in cs])) for k in ("typed_exact","semantic_agreement","type_accuracy")} for side in ("target","donor")} for b in SEM} for g in cs[0]["interventions"]}
        stats[a]={"groups":groups,"stability":{"valid_profiles":len(valid),"constant_profiles":len(profiles)-len(valid),"rank_correlation_pairs":len(cor),"mean_rank_correlation":float(np.mean(cor)) if cor else None},"order_counts":dict(Counter(c["grammar_fit"]["selected_order"] for c in cs if c["grammar_fit"] is not None)),"interventions":iv,"pairs":{f:{"pairs":sum(c["pairs"][f]["pairs"] for c in cs),"distinct_messages":sum(c["pairs"][f]["distinct_messages"] for c in cs),"joint_exact":{b:sum(c["pairs"][f]["joint_exact"][b] for c in cs) for b in SEM}} for f in cs[0]["pairs"]}}
    return {"schema":1,"cases":len(cases),"fit_rows":sum(c["train_count"] for c in cases),"query_events":sum(c["query_events"] for c in cases),"unique_queries":sum(c["unique_queries"] for c in cases),"tests":tests,"armstats":stats,"scope":"Training-only conditional statistical observers; both numerical gates and causal evidence needed for grammar induction. No AST grammar inferred by the denotation probe."}
def main():
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["case","infer"]);p.add_argument("--seed",type=int);p.add_argument("--n0",type=Path);p.add_argument("--n2",type=Path);p.add_argument("--n3",type=Path);p.add_argument("--root",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.phase=="case":
        rows=n0_load(a.n0);data=n3_load(a.n3/"dataset.json");assert a.seed in CFG["seeds"]
        for arm in CFG["arms"]:case(a.seed,arm,a.n2,a.n3,rows,data,a.out)
    else:
        cases=[json.loads(p.read_text()) for p in sorted(a.root.rglob("*_case.json"))]
        result=infer(cases);dump(a.out/"inference.json",result);print("N4_INFERENCE "+json.dumps({k:v for k,v in result.items() if k!="armstats"},allow_nan=False),flush=True)
if __name__=="__main__":main()
