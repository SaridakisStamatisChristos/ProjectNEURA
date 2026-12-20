"""Separate prefix oracle, stress-contract and frozen evidence audit."""
import argparse,gzip,json,math,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import verify_n0 as ref
import verify_n2 as v2
import n2_composition as m
import n3_recursive as n3

def shape(t):return () if isinstance(t,str) else tuple(map(shape,t[1:]))
def repeated(t):
    if isinstance(t,str):return False
    stack=[(t,frozenset())]
    while stack:
        node,seen=stack.pop()
        if isinstance(node,str):continue
        if node[0] in seen:return True
        stack.extend((c,seen|{node[0]}) for c in node[1:])
    return False
def verify_data(n0p,out):
    n0=n3.load_n0(n0p);raw=(out/"dataset.json").read_bytes();data=json.loads(raw)
    assert ref.digest(raw)==json.loads((out/"generation_summary.json").read_text())["dataset_sha256"]
    old=n0["records"]+n0["aliases"];trees={r["canonical_sha256"] for r in old};sem={ref.check_row(r) for r in old}
    train_shapes={shape(r["tree"]) for r in n0["records"] if r["split"]=="train"}
    rows=data["records"];counts=Counter()
    for r in rows:
        key=ref.check_row(r);assert key not in sem and r["canonical_sha256"] not in trees
        sem.add(key);trees.add(r["canonical_sha256"])
        assert r["depth"] in (4,5) and r["nodes"]<=25 and r["split"]=="depth"+str(r["depth"])
        fam=r["family"]
        if fam=="repeat":assert repeated(r["tree"])
        elif fam=="novel_branch":assert sum(isinstance(c,list) for c in r["tree"][1:])>=2 and shape(r["tree"]) not in train_shapes
        else:assert fam in ("scope_reversal","role_swap")
        if fam in ("repeat","novel_branch"):assert r["pair_id"] is None and r["pair_member"] is None
        counts[r["depth"],fam,r["type"]]+=1
    expected={(d,f,k):n for d in (4,5) for f,k,n in (("repeat","I",12),("repeat","B",12),("novel_branch","I",12),("novel_branch","B",12),("scope_reversal","B",24),("role_swap","I",12),("role_swap","B",12))}
    assert counts==expected and len(rows)==192
    used=set()
    for pid,p in enumerate(data["pairs"]):
        assert pid==p["id"];i,j=p["indices"];assert i!=j and not used.intersection((i,j));used.update((i,j))
        a,b=p["operands"];pa,pb=ref.parse(a),ref.parse(b);d=p["depth"];k=p["type"]
        if p["family"]=="scope_reversal":
            assert pa[1]==pb[1]=="B" and pa[2]==d-2 and pb[2]<=d-2 and k=="B"
            ts=[["not","and",*a,*b],["and","not",*a,*b]]
        else:
            assert p["family"]=="role_swap" and pa[1]==pb[1]=="I" and pa[2]==d-1 and pb[2]<=d-1
            op="sub" if k=="I" else "lt";ts=[[op,*a,*b],[op,*b,*a]]
        for mem,idx,t in zip((0,1),(i,j),ts):
            r=rows[idx];parsed=ref.parse(t)
            assert (r["pair_id"],r["pair_member"],r["family"],r["depth"],r["type"])==(pid,mem,p["family"],d,k)
            assert parsed[0]==r["tree"] and parsed[6].hex()==r["denotation"]
        assert rows[i]["denotation"]!=rows[j]["denotation"]
    assert used=={i for i,r in enumerate(rows) if r["pair_id"] is not None} and len(data["pairs"])==48
    audit=data["generation_audit"];assert len(audit)==14
    for a in audit:
        n=expected[a["depth"],a["family"],a["type"]]
        assert a["accepted_units"]==(n//2 if a["family"] in ("scope_reversal","role_swap") else n)
        assert a["accepted_units"]+sum(a["rejected"].values())==a["attempts"]<=150000
    result={"result":"PASS","dataset_sha256":ref.digest(raw),"rows":192,"pairs":48,"truth_table_comparisons":192*108,"strata":14,"disjoint_from_N0":True}
    m.dump(out/"dataset_verification.json",result);print("N3_DATA_VERIFY "+json.dumps(result),flush=True)
def verify_cases(root,out):
    data=json.loads((out/"dataset.json").read_text());rows=data["records"];x,l,ch=n3.inputs(rows)
    cases=json.loads((out/"cases.json").read_text())
    assert len(cases)==120 and {(c["seed"],c["arm"]) for c in cases}=={(s,a) for s in n3.CFG["seeds"] for a in n3.CFG["arms"]}
    checks=0;groups=0
    for c in cases:
        seed,arm=c["seed"],c["arm"];p=n3.find_weight(root,seed,arm)
        assert c["weight_sha256"]==n3.sha(p) and c["training_events"]==0
        f=out/f"{seed}_{arm}_eval.jsonl.gz";assert c["event_sha256"]==n3.sha(f)
        es=v2.read(f);assert [e[0] for e in es]==list(range(len(rows)))
        w=torch.load(p,map_location="cpu",weights_only=True)
        s=m.Sender(arm) if arm in m.LEARNED else None
        if s:s.load_state_dict(w["sender"]);s.eval()
        r=m.Receiver();r.load_state_dict(w["receiver"]);r.eval()
        rng=m.gen(seed*100+35)
        with torch.no_grad():
            for j in range(0,len(rows),64):
                idx=list(range(j,min(j+64,len(rows))));actual=es[j:j+len(idx)]
                table=torch.zeros(len(idx),m.CAP,dtype=torch.long)
                wire,ids=m.wire_for(arm,s,x[idx],l[idx],ch[idx],list(range(len(idx))),table,rng,False)
                assert [e[1] for e in actual]==ids.tolist()
                assert [e[2] for e in actual]==m.pred_lists(r.decode(wire))
                for i,msg,pred in actual:
                    assert len(msg)==(0 if arm=="no_channel" else 8) and all(type(z)==int and 0<=z<8 for z in msg)
                    assert np.allclose(v2.score(rows[i],pred),m.score(rows[i],pred),rtol=0,atol=1e-12);checks+=1
        for key,inds in n3.groups(rows).items():
            refmet=n3.metric(rows,es,inds,v2.score)
            assert set(refmet)==set(c["metrics"][key])
            assert all(math.isclose(v,c["metrics"][key][k],abs_tol=1e-12) for k,v in refmet.items());groups+=1
        assert n3.pair_metrics(data,es,v2.score)==c["pairs"]
    result={"result":"PASS","cases":len(cases),"frozen_replays":checks,"semantic_oracle_checks":checks,"metric_groups":groups,"pair_checks":len(cases)*len(data["pairs"]),"new_training_events":0}
    m.dump(out/"verification.json",result);print("N3_VERIFY "+json.dumps(result),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["data","cases"]);p.add_argument("--n0",type=Path);p.add_argument("--root",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if a.phase=="data":verify_data(a.n0,a.out)
    else:verify_cases(a.root,a.out)
if __name__=="__main__":main()
