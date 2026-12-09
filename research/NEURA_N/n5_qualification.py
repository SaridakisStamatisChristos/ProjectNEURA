"""N5 cross-gate semantic qualification, confounds, engineered controls."""
import argparse,gzip,hashlib,json,math,itertools
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import verify_n0 as ref
ROOT=Path(__file__).parent
CFG=json.loads((ROOT/"n5_protocol.json").read_text())
TOKENS=tuple("add sub mul neg if eq lt not and or x y z 0 1 2 p q F T".split());EOS=len(TOKENS)
HELD=("composition","shape","depth4","depth5")
KEYS=("valid_parse","canonical_exact","semantic_exact","semantic_agreement")
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with gzip.open(p,"rt") as f:return [json.loads(s) for s in f]
def find(root,name):
    fs=list(root.rglob(name));assert len(fs)==1,(name,len(fs));return fs[0]
@lru_cache(maxsize=50000)
def parse(p):
    if not p or p[-1]!=EOS or any(type(i)!=int or not 0<=i<EOS for i in p[:-1]):return None
    try:return ref.parse([TOKENS[i] for i in p[:-1]])
    except ValueError:return None
def score(r,p):
    z=parse(tuple(p))
    if z is None:return (0,0,0,0.)
    t,k,_,_,_,_,v=z;ce=int(t==r["tree"])
    if k!=r["type"]:return (1,ce,0,0.)
    truth=bytes.fromhex(r["denotation"])
    return (1,ce,int(v==truth),sum(a==b for a,b in zip(v,truth))/len(v))
def load(n0,n3):
    assert sha(n0)==CFG["sources"]["n0_sha"] and sha(n3)==CFG["sources"]["n3_sha"]
    a=json.loads(n0.read_text());b=json.loads(n3.read_text());rows=a["records"]+a["aliases"]
    for r in rows+b["records"]:ref.check_row(r)
    return a,b,rows
def n3_groups(rows):
    g=defaultdict(list)
    for i,r in enumerate(rows):
        n=r["nodes"];size="1-8" if n<=8 else "9-16" if n<=16 else "17-25"
        for k in ("all","depth"+str(r["depth"]),r["family"],"size_"+size,"type_"+r["type"]):g[k].append(i)
    return g
def replay(root,rows,gate):
    cases=[];metric_checks=0;aliases=[];confounds=[];example=[]
    if gate=="N3":spec=json.loads(find(root,"cases.json").read_text());summaries={(c["seed"],c["arm"]):c for c in spec}
    else:summaries={}
    if gate=="N3":groups=n3_groups(rows)
    else:groups={s:[i for i,r in enumerate(rows) if r["split"]==s] for s in set(r["split"] for r in rows)}
    source={r["canonical_sha256"]:i for i,r in enumerate(rows) if r["split"]=="train"}
    alias=[(source[r["source_canonical_sha256"]],i) for i,r in enumerate(rows) if r["split"]=="alias_diagnostic"]
    for path in sorted(root.rglob("*_eval.jsonl.gz")):
        stem=path.name[:-len("_eval.jsonl.gz")];seed,arm=stem.split("_",1);seed=int(seed)
        es=read(path);assert [e[0] for e in es]==list(range(len(rows)))
        a=np.asarray([score(rows[i],p) for i,_,p in es])
        summary=summaries[seed,arm] if gate=="N3" else json.loads((path.parent/(stem+"_summary.json")).read_text())
        sm=summary["splits" if gate=="N1" else "metrics"]
        for g,inds in groups.items():
            t=sm[g];v=a[inds].mean(0);assert np.allclose(v,[t[k] for k in KEYS],rtol=0,atol=1e-12);metric_checks+=4
        if gate!="N3":
            held=[i for s in HELD for i in groups[s]]
            cases.append({"seed":seed,"arm":arm,"heldout_count":int(a[held,2].sum()),"heldout_n":len(held)})
            count={"seed":seed,"arm":arm,"pairs":len(alias),"same_message":0,"both_semantically_correct":0,"same_prediction_denotation":0}
            for i,j in alias:
                count["same_message"]+=es[i][1]==es[j][1];count["both_semantically_correct"]+=int(a[i,2]*a[j,2])
                p,q=parse(tuple(es[i][2])),parse(tuple(es[j][2]))
                count["same_prediction_denotation"]+=p is not None and q is not None and (p[1],p[6])==(q[1],q[6])
                if len(example)<48 and (es[i][1]!=es[j][1] or not (a[i,2] and a[j,2])):example.append({"gate":gate,"seed":seed,"arm":arm,"source_index":i,"alias_index":j,"source_message":es[i][1],"alias_message":es[j][1],"source_prediction":es[i][2],"alias_prediction":es[j][2]})
            aliases.append(count)
            if gate=="N2":
                def key(i):r=rows[i];return (r["depth"],r["nodes"],r["type"])
                dev=defaultdict(list);test=defaultdict(list)
                for i in groups["dev"]:dev[key(i)].append(i)
                for i in groups["composition"]+groups["shape"]:test[key(i)].append(i)
                shared=sorted(set(dev)&set(test));weights=[min(len(dev[k]),len(test[k])) for k in shared];total=sum(weights);assert total>0
                confounds.append({"seed":seed,"arm":arm,"shared_strata":len(shared),"dev_rows":sum(len(dev[k]) for k in shared),"test_rows":sum(len(test[k]) for k in shared),"common_weight":total,"dev_exact":sum(w*a[dev[k],2].mean() for k,w in zip(shared,weights))/total,"test_exact":sum(w*a[test[k],2].mean() for k,w in zip(shared,weights))/total,"dev_agreement":sum(w*a[dev[k],3].mean() for k,w in zip(shared,weights))/total,"test_agreement":sum(w*a[test[k],3].mean() for k,w in zip(shared,weights))/total})
        else:cases.append({"seed":seed,"arm":arm,"heldout_count":int(a[:,2].sum()),"heldout_n":len(rows)})
    assert len(cases)==120 and len({(c["seed"],c["arm"]) for c in cases})==120
    if gate=="N1":
        cfg=json.loads((ROOT/"n1_protocol.json").read_text());assert {(c["seed"],c["arm"]) for c in cases}==set(itertools.product(cfg["confirm_seeds"],cfg["arms"]))
    else:
        cfg=json.loads((ROOT/"n2_protocol.json").read_text());assert {(c["seed"],c["arm"]) for c in cases}==set(itertools.product(cfg["confirm_seeds"],cfg["arms"]))
    return {"gate":gate,"cases":len(cases),"semantic_replays":len(cases)*len(rows),"metric_checks":metric_checks,"heldout_by_arm":{a:{"success":sum(c["heldout_count"] for c in cases if c["arm"]==a),"n":sum(c["heldout_n"] for c in cases if c["arm"]==a)} for a in sorted(set(c["arm"] for c in cases))},"cases_detail":cases,"alias_by_arm":{a:{k:sum(c[k] for c in aliases if c["arm"]==a) for k in ("pairs","same_message","both_semantically_correct","same_prediction_denotation")} for a in sorted(set(c["arm"] for c in aliases))},"alias_cases":aliases,"alias_counterexamples":example,"common_support":confounds}
def n4_replay(root,rows,data3):
    n0n=len(rows);allrows=rows+data3["records"];held=[i for i,r in enumerate(rows) if r["split"] in HELD]
    types=np.array([0 if r["type"]=="I" else 1 for r in allrows]);vals=np.array([list(bytes.fromhex(r["denotation"])) for r in allrows])
    cases=[];checks=pairchecks=0
    for p in sorted(root.rglob("*_case.json")):
        c=json.loads(p.read_text());seed,arm=c["seed"],c["arm"];rp=p.parent/f"{seed}_{arm}_predictions.json.gz";assert sha(rp)==c["raw_sha256"]
        with gzip.open(rp,"rt") as f:raw=json.load(f)
        ix=np.array(raw["mapping"]);q=ix[held];n=len(held);assert n==320 and c["train_count"]==380
        for model,d in raw["semantic"].items():
            k=np.array(d["type"]);v=np.array([list(bytes.fromhex(t)) for t in d["denotation"]]);correct=k[q]==types[held];exact=(v[q]==vals[held]).all(1)&correct;agree=(v[q]==vals[held]).mean(1)*correct
            o=c["metrics"]["heldout"]["semantic"][model];assert int(exact.sum())==o["exact_count"] and np.allclose([exact.mean(),agree.mean(),correct.mean()],[o[k] for k in ("typed_exact","semantic_agreement","type_accuracy")],rtol=0,atol=1e-12);checks+=n
            for fam in ("scope_reversal","role_swap"):
                ps=[p for p in data3["pairs"] if p["family"]==fam];i,j=np.array([p["indices"] for p in ps]).T+n0n;aa,bb=ix[i],ix[j]
                joint=int(((k[aa]==types[i])&(k[bb]==types[j])&(v[aa]==vals[i]).all(1)&(v[bb]==vals[j]).all(1)).sum());assert joint==c["pairs"][fam]["joint_exact"][model];pairchecks+=len(ps)
        cases.append((seed,arm))
    assert len(cases)==120 and len(set(cases))==120
    return {"cases":120,"heldout_semantic_checks":checks,"pair_checks":pairchecks,"result":"PASS"}
def leakage(n0,n3,rows):
    primary=n0["records"];alias=n0["aliases"];train=[r for r in primary if r["split"]=="train"];held=[r for r in primary if r["split"] in HELD]
    for key in ("canonical_sha256","semantic_sha256"):
        assert len({r[key] for r in primary})==770 and not {r[key] for r in rows}&{r[key] for r in n3["records"]}
    canonical={r["canonical_sha256"]:r for r in train};sem={r["semantic_sha256"]:r for r in train};leaky={r["canonical_sha256"]:r for r in train+held}
    allrows=rows+n3["records"];codes={r["canonical_sha256"]:i for i,r in enumerate(allrows)}
    assert len(codes)==1002 and max(codes.values())<2**10
    def hits(rs,table,k):return sum(r[k] in table and table[r[k]]["denotation"]==r["denotation"] and table[r[k]]["type"]==r["type"] for r in rs)
    index_hits=sum(allrows[codes[r["canonical_sha256"]]]["canonical_sha256"]==r["canonical_sha256"] for r in allrows)
    result={"train":len(train),"clean_heldout":len(held),"clean_canonical_lookup_exact":hits(held,canonical,"canonical_sha256"),"clean_semantic_key_oracle_exact":hits(held,sem,"semantic_sha256"),"deliberately_contaminated_canonical_lookup_exact":hits(held,leaky,"canonical_sha256"),"alias_count":len(alias),"alias_canonical_lookup_exact":hits(alias,canonical,"canonical_sha256"),"alias_semantic_key_oracle_exact":hits(alias,sem,"semantic_sha256"),"full_universe_index_oracle":{"bits":10,"rows":len(allrows),"exact":index_hits,"side_information":"full test vocabulary known in advance; deliberately invalid emergence comparator"},"N3_depth_common_support_with_training":len({r["depth"] for r in train}&{r["depth"] for r in n3["records"]})}
    assert result["clean_canonical_lookup_exact"]==result["clean_semantic_key_oracle_exact"]==result["alias_canonical_lookup_exact"]==0 and result["deliberately_contaminated_canonical_lookup_exact"]==320 and result["alias_semantic_key_oracle_exact"]==40 and index_hits==1002
    return result
VOC={k:tuple(t for t in TOKENS if (ref.OPS[t][0] if t in ref.OPS else ref.TERM[t])==k) for k in ("I","B")}
assert all(len(v)<=16 for v in VOC.values())
def flatten(t):return [t] if isinstance(t,str) else [t[0]]+[s for c in t[1:] for s in flatten(c)]
def encode(r,frame):
    bits=("00" if r["type"]=="I" else "01")+"".join(format(VOC[ref.OPS[t][0] if t in ref.OPS else ref.TERM[t]].index(t),"04b") for t in r["observation"])
    if frame:return bits.ljust(24,"0") if len(bits)<=24 else "10"+"0"*22
    return bits
def decode(bits,frame):
    if any(v not in "01" for v in bits) or (frame and len(bits)!=24) or len(bits)<2:return "invalid",None
    header=bits[:2]
    if header=="10":return ("overflow",None) if frame and bits[2:]=="0"*22 else ("invalid",None)
    if header not in ("00","01"):return "invalid",None
    toks=[];pos=2;stack=["I" if header=="00" else "B"]
    while stack:
        k=stack.pop()
        if pos+4>len(bits):return "invalid",None
        idx=int(bits[pos:pos+4],2);pos+=4
        if idx>=len(VOC[k]):return "invalid",None
        t=VOC[k][idx];toks.append(t)
        if t in ref.OPS:stack.extend(reversed(ref.OPS[t][1]))
    if (frame and any(c!="0" for c in bits[pos:])) or (not frame and pos!=len(bits)):return "invalid",None
    try:p=ref.parse(toks)
    except ValueError:return "invalid",None
    if flatten(p[0])!=toks:return "invalid",None
    return "valid",p
def grammar(rows,out):
    groups=defaultdict(Counter);raw=[];frames={};full=set();flips=Counter();examples=[]
    for i,r in enumerate(rows):
        group=("N3_"+r["split"]) if "family" in r else r["split"];g=groups[group];g["n"]+=1
        b=encode(r,False);assert len(b)==2+4*r["nodes"] and b not in full;full.add(b);status,p=decode(b,False);assert status=="valid" and p[0]==r["tree"] and p[6].hex()==r["denotation"];g["full_exact"]+=1;g["full_bits"]+=len(b)
        w=encode(r,True);status,p=decode(w,True);g["frame_bits"]+=24
        if status=="overflow":
            assert r["nodes"]>5;g["overflow"]+=1;raw.append([i,w,b,"overflow"]);continue
        assert status=="valid" and p[0]==r["tree"] and p[6].hex()==r["denotation"] and r["nodes"]<=5
        assert w not in frames;frames[w]=i;g["fixed_exact"]+=1;raw.append([i,w,b,"valid"])
        for j in range(24):
            z=w[:j]+("1" if w[j]=="0" else "0")+w[j+1:];s,q=decode(z,True);flips[s]+=1
            if s=="valid":
                same=q[1]==r["type"] and q[6].hex()==r["denotation"];flips["valid_same_semantics" if same else "valid_changed_semantics"]+=1
                if not same and len(examples)<32:examples.append({"row":i,"position":j,"original":w,"corrupted":z,"decoded_tree":q[0]})
    bad=["", "1", "11"+"0"*22,"10"+"0"*21+"1","01"+"1111"+"0"*18,"0"*23]
    assert all(decode(w,True)[0]=="invalid" for w in bad)
    with gzip.open(out/"engineered_frames.jsonl.gz","wt") as f:
        for x in raw:f.write(json.dumps(x,separators=(",",":"))+"\n")
    return {"groups":{k:dict(v) for k,v in sorted(groups.items())},"full_roundtrip":len(full),"fixed_roundtrip":len(frames),"fixed_overflow":len(rows)-len(frames),"nonoverflow_collisions":0,"single_bit_tests":len(frames)*24,"single_bit_outcomes":dict(flips),"malformed_rejections":len(bad),"counterexamples":examples,"scope":"Hand-engineered typed grammar, not emergent; overflow counted as unsuccessful under 24-bit cap."}
def main():
    p=argparse.ArgumentParser()
    for a in ("n0","n1","n2","n3","n4","out"):p.add_argument("--"+a,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    n0,n3,rows=load(a.n0,a.n3/"dataset.json")
    result={"schema":1,"result":"PASS","truth_table_rows":len(rows)+len(n3["records"]),"replays":[replay(a.n1,rows,"N1"),replay(a.n2,rows,"N2"),replay(a.n3,n3["records"],"N3")],"observer":n4_replay(a.n4,rows,n3),"leakage":leakage(n0,n3,rows),"engineered":grammar(rows+n3["records"],a.out)}
    dump(a.out/"crossgate.json",result)
    concise={**result,"replays":[{k:v for k,v in c.items() if k not in ("cases_detail","alias_cases","alias_counterexamples","common_support")} for c in result["replays"]]}
    c=result["replays"][1]["common_support"];concise["common_support"]={a:{k:float(np.mean([v[k] for v in c if v["arm"]==a])) for k in ("shared_strata","dev_rows","test_rows","common_weight","dev_exact","test_exact","dev_agreement","test_agreement")} for a in sorted(set(v["arm"] for v in c))}
    concise["engineered"]={k:v for k,v in result["engineered"].items() if k!="counterexamples"}
    print("N5_CROSSGATE "+json.dumps(concise,allow_nan=False),flush=True)
if __name__=="__main__":main()
