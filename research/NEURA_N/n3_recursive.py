"""N3: prospective disjoint depth 4/5 stress; frozen N2 models, no fitting."""
import argparse, gzip, hashlib, json, math, random
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import n0_environment as env
import n2_composition as m
from n2_inference import exact_signflip

ROOT=Path(__file__).parent
CFG=json.loads((ROOT/"n3_protocol.json").read_text())
D=CFG["dataset"]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load_n0(p):
    assert sha(p)==CFG["n0_dataset_sha256"]
    return json.loads(p.read_text())
def shape(t):
    return () if isinstance(t,str) else tuple(shape(x) for x in t[1:])
def repeated(t,anc=()):
    return False if isinstance(t,str) else t[0] in anc or any(repeated(x,anc+(t[0],)) for x in t[1:])
def build(n0):
    rng=random.Random(D["seed"])
    old=n0["records"]+n0["aliases"]
    seen_c={r["canonical_sha256"] for r in old};seen_s={r["semantic_sha256"] for r in old}
    shapes={shape(r["tree"]) for r in n0["records"] if r["split"]=="train"}
    records=[];audit=[];pairs=[]
    for d in D["depths"]:
        strata=[("repeat","I",12),("repeat","B",12),("novel_branch","I",12),("novel_branch","B",12),
                ("scope_reversal","B",12),("role_swap","I",6),("role_swap","B",6)]
        for family,k,quota in strata:
            have=0;attempts=0;reject=Counter()
            while have<quota and attempts<D["max_attempts_per_quota"]:
                attempts+=1;operands=None
                if family in ("repeat","novel_branch"):
                    t=env.generate(rng,k,d);ts=[t]
                    if family=="repeat" and not repeated(t):
                        reject["family"]+=1;continue
                    if family=="novel_branch" and (sum(not isinstance(x,str) for x in t[1:])<2 or shape(t) in shapes):
                        reject["family"]+=1;continue
                elif family=="scope_reversal":
                    a=env.generate(rng,"B",d-2);b=env.generate(rng,"B",rng.randrange(d-1))
                    ts=[env.canonical(("not",("and",a,b))),env.canonical(("and",("not",a),b))]
                    operands=[env.observation(a),env.observation(b)]
                else:
                    a=env.generate(rng,"I",d-1);b=env.generate(rng,"I",rng.randrange(d))
                    op="sub" if k=="I" else "lt"
                    ts=[env.canonical((op,a,b)),env.canonical((op,b,a))]
                    operands=[env.observation(a),env.observation(b)]
                if any(env.depth(t)!=d or env.nodes(t)>D["max_nodes"] for t in ts):
                    reject["depth_or_size"]+=1;continue
                rs=[env.record(t,"depth"+str(d)) for t in ts]
                cs={r["canonical_sha256"] for r in rs};ss={r["semantic_sha256"] for r in rs}
                if len(cs)!=len(rs) or cs&seen_c:
                    reject["canonical_duplicate"]+=1;continue
                if len(ss)!=len(rs) or ss&seen_s:
                    reject["semantic_duplicate"]+=1;continue
                pid=len(pairs) if operands is not None else None
                if pid is not None:
                    pairs.append({"id":pid,"family":family,"depth":d,"type":k,"operands":operands,"indices":[len(records),len(records)+1]})
                for member,r in enumerate(rs):
                    r.update(family=family,pair_id=pid,pair_member=member if pid is not None else None)
                    records.append(r)
                seen_c.update(cs);seen_s.update(ss);have+=1
            if have!=quota:raise RuntimeError(f"quota exhausted {d=} {family=} {k=} {have=} {reject=}")
            audit.append({"depth":d,"family":family,"type":k,"accepted_units":have,"attempts":attempts,"rejected":dict(reject)})
    return {"schema":1,"records":records,"pairs":pairs,"generation_audit":audit,
            "assignment_order":n0["assignment_order"],"variable_order":n0["variable_order"]}
def payload(x):return (json.dumps(x,sort_keys=True,separators=(",",":"))+"\n").encode()
def generate(n0_path,out):
    n0=load_n0(n0_path);data=build(n0);raw=payload(data)
    assert raw==payload(build(n0))
    out.mkdir(parents=True,exist_ok=True);p=out/"dataset.json";p.write_bytes(raw)
    result={"dataset_sha256":sha(p),"rows":len(data["records"]),"pairs":len(data["pairs"]),"depth_counts":dict(Counter(r["depth"] for r in data["records"])),"attempts":sum(x["attempts"] for x in data["generation_audit"]),"deterministic":True}
    m.dump(out/"generation_summary.json",result);print("N3_GENERATE "+json.dumps(result),flush=True)
def inputs(rows):
    x=[];l=[];ch=[]
    for r in rows:
        toks=r["observation"];ids=[m.TID[t] for t in toks];children=[[-1]*3 for _ in range(m.W)]
        def visit(i):
            start=i;s=toks[i];i+=1
            if s in env.SIGNATURES:
                for j,_ in enumerate(env.SIGNATURES[s][1]):
                    children[start][j]=i;i=visit(i)
            return i
        assert visit(0)==len(ids) and 1<=len(ids)<=m.W
        x.append(ids+[m.PAD]*(m.W-len(ids)));l.append(len(ids));ch.append(children)
    return torch.tensor(x),torch.tensor(l),torch.tensor(ch)
def groups(rows):
    g=defaultdict(list)
    for i,r in enumerate(rows):
        n=r["nodes"];size="1-8" if n<=8 else "9-16" if n<=16 else "17-25"
        for key in ("all","depth"+str(r["depth"]),r["family"],"size_"+size,"type_"+r["type"]):g[key].append(i)
    return g
def metric(rows,events,inds,score=m.score):
    a=np.asarray([score(rows[i],events[i][2]) for i in inds]);n=len(inds)
    freq=Counter(tuple(events[i][1]) for i in inds)
    return dict(n=n,valid_parse=float(a[:,0].mean()),canonical_exact=float(a[:,1].mean()),semantic_exact=float(a[:,2].mean()),semantic_count=int(a[:,2].sum()),semantic_agreement=float(a[:,3].mean()),wire_bits=3*sum(len(events[i][1]) for i in inds)/n,distinct_messages=len(freq),message_entropy=-sum(c/n*math.log2(c/n) for c in freq.values()))
def pair_metrics(data,events,score=m.score):
    result={}
    for fam in ("scope_reversal","role_swap"):
        ps=[p for p in data["pairs"] if p["family"]==fam]
        good=distinct=swapped=0
        for p in ps:
            i,j=p["indices"];a,b=events[i],events[j]
            good+=score(data["records"][i],a[2])[2]*score(data["records"][j],b[2])[2]
            distinct+=a[1]!=b[1]
            swapped+=score(data["records"][i],b[2])[2]*score(data["records"][j],a[2])[2]
        result[fam]={"pairs":len(ps),"joint_exact":good,"message_discrimination":distinct,"cross_swapped_joint_exact":swapped}
    return result
def find_weight(root,seed,arm):
    paths=list(root.rglob(f"{seed}_{arm}_weights.pt"));assert len(paths)==1
    return paths[0]
def frozen(data,root,out):
    assert sha(out/"dataset.json")==json.loads((out/"generation_summary.json").read_text())["dataset_sha256"]
    rows=data["records"];x,l,ch=inputs(rows);g=groups(rows);cases=[]
    for seed in CFG["seeds"]:
        for arm in CFG["arms"]:
            p=find_weight(root,seed,arm);digest=sha(p);w=torch.load(p,map_location="cpu",weights_only=True)
            s=m.Sender(arm) if arm in m.LEARNED else None
            if s:s.load_state_dict(w["sender"]);s.eval()
            else:assert w["sender"] is None
            r=m.Receiver();r.load_state_dict(w["receiver"]);r.eval()
            rng=m.gen(seed*100+35);events=[]
            with torch.no_grad():
                for j in range(0,len(rows),64):
                    idx=list(range(j,min(j+64,len(rows))))
                    if arm in m.LEARNED:ids=s(x[idx],l[idx],ch[idx]).argmax(-1)
                    elif arm=="random":ids=torch.randint(m.A,(len(idx),m.CAP),generator=rng)
                    elif arm=="holistic":ids=torch.zeros(len(idx),m.CAP,dtype=torch.long)
                    else:ids=torch.empty(len(idx),0,dtype=torch.long)
                    wire=torch.zeros(len(idx),m.CAP,m.A) if arm=="no_channel" else F.one_hot(ids,m.A).float()
                    events.extend([i,msg,pred] for i,msg,pred in zip(idx,ids.tolist(),m.pred_lists(r.decode(wire))))
            assert sha(p)==digest
            stem=f"{seed}_{arm}";f=out/(stem+"_eval.jsonl.gz")
            with gzip.open(f,"wt") as stream:
                for e in events:m.event(stream,e)
            cases.append({"seed":seed,"arm":arm,"weight_sha256":digest,"event_sha256":sha(f),"params_sender":sum(p.numel() for p in s.parameters()) if s else 0,"params_receiver":sum(p.numel() for p in r.parameters()),"training_events":0,"metrics":{k:metric(rows,events,inds) for k,inds in g.items()},"pairs":pair_metrics(data,events)})
    m.dump(out/"cases.json",cases)
    print("N3_FROZEN "+json.dumps({"cases":len(cases),"events":len(cases)*len(rows),"new_training_events":0}),flush=True)
def infer(cases,n2):
    seeds=CFG["seeds"];arms=CFG["arms"];lookup={(c["seed"],c["arm"]):c for c in cases}
    assert len(cases)==len(seeds)*len(arms) and set(lookup)=={(s,a) for s in seeds for a in arms}
    def count(s,a):return lookup[s,a]["metrics"]["all"]["semantic_count"]
    n=192;rng=np.random.default_rng(CFG["primary"]["bootstrap_seed"]);contrasts=[]
    for a in CFG["primary"]["contrasts"]:
        d=[count(s,a)-max(count(s,b) for b in ("holistic","random","no_channel")) for s in seeds]
        delta=np.asarray(d)/n
        boot=delta[rng.integers(len(seeds),size=(CFG["primary"]["bootstrap_samples"],len(seeds)))].mean(1)
        contrasts.append(dict(arm=a,delta=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),p=exact_signflip(d),seed_count_differences=d))
    prev=0
    for j,c in enumerate(sorted(contrasts,key=lambda c:c["p"])):
        prev=max(prev,min(1.,c["p"]*(len(contrasts)-j)));c["holm_p"]=prev
        c["supported_numeric"]=bool(c["delta"]>=.05 and c["ci95"][0]>0 and c["holm_p"]<.05)
    stats={}
    for a in arms:
        cs=[lookup[s,a] for s in seeds];metrics={}
        for g in cs[0]["metrics"]:
            metrics[g]={k:float(np.mean([c["metrics"][g][k] for c in cs])) for k in cs[0]["metrics"][g]}
        pairs={f:{k:sum(c["pairs"][f][k] for c in cs) for k in cs[0]["pairs"][f]} for f in cs[0]["pairs"]}
        stats[a]={"primary":sum(count(s,a) for s in seeds)/(n*len(seeds)),"per_seed_counts":[count(s,a) for s in seeds],"mean_metrics":metrics,"pairs":pairs,"params_sender":cs[0]["params_sender"],"params_receiver":cs[0]["params_receiver"],"N0_depth_reference":{d:n2["armstats"][a]["mean_metrics"][d] for d in ("depth4","depth5")}}
    return {"schema":1,"cases":len(cases),"events":len(cases)*n,"new_training_events":0,"rows":n,"armstats":stats,"contrasts":contrasts,"scope":"finite depth 4/5; model-assisted N2 frozen weights; numerical support alone is insufficient for productive causal reuse"}
def main():
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["generate","evaluate","infer"]);p.add_argument("--n0",type=Path);p.add_argument("--root",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if a.phase=="generate":generate(a.n0,a.out)
    elif a.phase=="evaluate":frozen(json.loads((a.out/"dataset.json").read_text()),a.root,a.out)
    else:
        n2=json.loads((ROOT/"n2_confirm_evidence.json").read_text())
        if "armstats" not in n2:
            n2=next(v for v in n2.values() if isinstance(v,dict) and "armstats" in v)
        result=infer(json.loads((a.out/"cases.json").read_text()),n2);m.dump(a.out/"inference.json",result)
        print("N3_INFERENCE "+json.dumps(result,allow_nan=False),flush=True)
if __name__=="__main__":main()
