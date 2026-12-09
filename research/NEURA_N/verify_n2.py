"""N2 reference semantic and intervention audit. Frozen model replay uses production
architecture and an independently parsed semantic oracle; not independent optimizer replication."""
import argparse, gzip, json, math, random
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import n2_composition as m
import verify_n0 as ref

def read(path):
    with gzip.open(path,"rt") as f:return [json.loads(s) for s in f]

def score(row,ids):
    if not ids or ids[-1]!=m.EOS or m.EOS in ids[:-1] or any(type(i)!=int or not 0<=i<m.EOS for i in ids[:-1]):return (0,0,0,0.)
    try:t,k,_,_,_,_,v=ref.parse([m.TOKENS[i] for i in ids[:-1]])
    except ValueError:return (0,0,0,0.)
    exact=int(t==row["tree"])
    if k!=row["type"]:return (1,exact,0,0.)
    truth=bytes.fromhex(row["denotation"])
    return (1,exact,int(v==truth),sum(a==b for a,b in zip(v,truth))/len(v))

def verify(data,seed,arm,out):
    rows,x,l,ch,y=data;stem=f"{seed}_{arm}"
    s= m.Sender(arm) if arm in m.LEARNED else None
    r=m.Receiver()
    weights=torch.load(out/(stem+"_weights.pt"),map_location="cpu",weights_only=True)
    r.load_state_dict(weights["receiver"]);r.eval()
    if s:s.load_state_dict(weights["sender"]);s.eval()
    train=[i for i,z in enumerate(rows) if z["split"]=="train"];table=m.codebook(train,seed,len(rows))
    training=read(out/(stem+"_train.jsonl.gz"));steps=m.CFG["training"]["steps"];batch=m.CFG["training"]["batch"]
    assert len(training)==steps
    rng=random.Random(seed*100+24);bits=0;sup=0
    for step,(j,idx,msg,loss) in enumerate(training):
        assert j==step and idx==[rng.choice(train) for _ in range(batch)] and len(msg)==batch and math.isfinite(loss)
        for i,w in zip(idx,msg):
            assert len(w)==(0 if arm=="no_channel" else 8) and all(type(v)==int and 0<=v<8 for v in w)
            if arm=="holistic":assert w==table[i].tolist()
            bits+=3*len(w);sup+=5*(len(rows[i]["observation"])+1)
    events=read(out/(stem+"_eval.jsonl.gz"));assert len(events)==len(rows)
    erng=m.gen(seed*100+25);checks=0
    with torch.no_grad():
        for i in range(0,len(rows),64):
            idx=list(range(i,min(i+64,len(rows))))
            actual=events[i:i+len(idx)]
            assert [e[0] for e in actual]==idx
            w,ids=m.wire_for(arm,s,x[idx],l[idx],ch[idx],idx,table,erng,False)
            assert [e[1] for e in actual]==ids.tolist()
            assert [e[2] for e in actual]==m.pred_lists(r.decode(w))
            for j,msg,p in actual:
                assert len(msg)==(0 if arm=="no_channel" else 8) and all(type(v)==int and 0<=v<8 for v in msg)
                assert np.allclose(score(rows[j],p),m.score(rows[j],p),rtol=0,atol=1e-12);checks+=1
    summary=json.loads((out/(stem+"_summary.json")).read_text())
    assert summary["training_events"]==steps*batch and summary["training_wire_bits"]==bits and summary["supervision_bits"]==sup
    for split,vals in summary["metrics"].items():
        es=[e for e in events if rows[e[0]]["split"]==split];n=len(es)
        assert vals["n"]==n
        a=np.asarray([score(rows[i],p) for i,msg,p in es]).mean(0)
        assert np.allclose(a,[vals[k] for k in ("valid_parse","canonical_exact","semantic_exact","semantic_agreement")],rtol=0,atol=1e-12)
        freq=Counter(tuple(e[1]) for e in es)
        assert vals["distinct_messages"]==len(freq)
        assert math.isclose(vals["message_entropy"],-sum(c/n*math.log2(c/n) for c in freq.values()),abs_tol=1e-12)
    interventions=read(out/(stem+"_interventions.jsonl.gz"))
    held=[i for split in ("composition","shape","depth4","depth5") for i,row in enumerate(rows) if row["split"]==split]
    assert [z[0] for z in interventions]==(held if arm!="no_channel" else [])
    stats=[]
    with torch.no_grad():
        for i,d,variants,pp in interventions:
            assert rows[i]["split"]==rows[d]["split"] and rows[i]["semantic_sha256"]!=rows[d]["semantic_sha256"]
            orig=events[i][1];assert variants[0]==events[d][1] and len(variants)==9
            for j,v in enumerate(variants[1:]):
                assert sum(a!=b for a,b in zip(orig,v))==1 and v[j]==(orig[j]+1)%8
            assert pp==m.pred_lists(r.decode(F.one_hot(torch.tensor(variants),8).float()))
            stats.append([score(rows[i],events[i][2])[2],score(rows[i],pp[0])[2],score(rows[d],pp[0])[2]]+[score(rows[i],p)[2] for p in pp[1:]])
    avg=np.asarray(stats).mean(0).tolist() if stats else None
    return {"arm":arm,"seed":seed,"training_events":steps*batch,"frozen_replays":checks,"intervention_replays":9*len(stats),"intervention_accuracy":avg,"metric_groups":len(summary["metrics"]),"params_sender":summary["params_sender"],"params_receiver":summary["params_receiver"],"metrics":summary["metrics"],"seconds":summary["seconds"],"result":"PASS"}

def main():
    p=argparse.ArgumentParser();p.add_argument("--phase",required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--dataset",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    assert a.seed in m.CFG[a.phase+"_seeds"]
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    data=m.data_load(a.dataset)
    result=[verify(data,a.seed,arm,a.out) for arm in m.CFG["arms"]]
    m.dump(a.out/"verification.json",result)
    print("N2_VERIFY "+json.dumps(result,allow_nan=False),flush=True)
if __name__=="__main__":main()
