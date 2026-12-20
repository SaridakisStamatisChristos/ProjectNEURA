"""Independent N1 raw-record auditor and NumPy GRU frozen inference reference."""
import argparse
from collections import Counter
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import random

import numpy as np
from verify_n0 import parse,serial

ROOT=Path(__file__).parent
CFG=json.loads((ROOT/"n1_protocol.json").read_text())
TOKENS=("add","sub","mul","neg","if","eq","lt","not","and","or","x","y","z","0","1","2","p","q","F","T")
ID={s:i for i,s in enumerate(TOKENS)}
EOS=20; PAD=21; BOS=22
H=CFG["model"]["hidden"]
HOLDOUT=("composition","shape","depth4","depth5")

def read_events(p):
    with gzip.open(p,"rt",encoding="utf-8") as f:
        return [json.loads(x) for x in f]

def wire_ok(m,arm):
    if not isinstance(m,list) or any(type(x) is not int or not 0<=x<8 for x in m):return False
    if arm.startswith("variable"):
        return 1<=len(m)<=8 and 0 not in m[:-1] and (m[-1]==0 or len(m)==8)
    if arm.startswith("no_channel"):return len(m)==0
    return len(m)==8
def prediction_ok(p):
    return isinstance(p,list) and 1<=len(p)<=26 and all(type(x) is int and 0<=x<=EOS for x in p) and EOS not in p[:-1] and (p[-1]==EOS or len(p)==26)

def padded(xs,width,pad):
    return np.array([list(x)+[pad]*(width-len(x)) for x in xs],dtype=np.int64)
def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-80,80)))
def gru(x,h,wi,wh,bi,bh):
    ir,iz,inn=np.split(x@wi.T+bi,3,axis=-1)
    hr,hz,hn=np.split(h@wh.T+bh,3,axis=-1)
    r=sigmoid(ir+hr);z=sigmoid(iz+hz)
    n=np.tanh(inn+r*hn)
    return n+z*(h-n)
def reference(w,prefix,inputs,cap,eos,pad,bos):
    n=len(inputs);lens=np.array([len(x) for x in inputs],dtype=np.int64)
    x=padded(inputs,max(1,int(lens.max())),(21 if prefix=="s_" else 8))
    def k(name):return w[prefix+name]
    h=np.zeros((n,H),dtype=np.float32)
    for t in range(x.shape[1]):
        nxt=gru(k("in_emb.weight")[x[:,t]],h,k("enc.weight_ih_l0"),k("enc.weight_hh_l0"),k("enc.bias_ih_l0"),k("enc.bias_hh_l0"))
        h=np.where((lens>t)[:,None],nxt,h)
    prev=np.full(n,bos,dtype=np.int64)
    active=np.ones(n,dtype=bool);sent=[]
    for _ in range(cap):
        h=gru(k("out_emb.weight")[prev],h,k("dec.weight_ih"),k("dec.weight_hh"),k("dec.bias_ih"),k("dec.bias_hh"))
        logits=h@k("head.weight").T+k("head.bias")
        a=logits.argmax(1);prev=np.where(active,a,pad);sent.append(prev)
        if eos is not None:active=active&(a!=eos)
    return [[int(v) for v in x if v!=pad] for x in np.stack(sent,axis=1)]
def score(row,pred):
    target=[ID[x] for x in row["observation"]]+[EOS]
    aligned=sum(x==y for x,y in zip(target,pred))/max(len(target),len(pred))
    if pred[-1]!=EOS:return (0,0,0,0.,aligned)
    try: t,k,_,_,_,_,v=parse([TOKENS[x] for x in pred[:-1]])
    except (ValueError,IndexError):return (0,0,0,0.,aligned)
    canonical=int(serial(t)==serial(row["tree"]))
    truth=bytes.fromhex(row["denotation"])
    exact=int(k==row["type"] and v==truth)
    agreement=sum(x==y for x,y in zip(v,truth))/len(truth) if k==row["type"] else 0.
    return (1,canonical,exact,agreement,aligned)
def quantize(v):
    return int(np.rint(np.float32(v)*np.float32(255)))
def paired_signflip(d):
    # Accuracy differences are multiples of 1/320. Work in exact integer counts.
    x=np.rint(np.asarray(d)*320).astype(np.int64)
    assert np.max(np.abs(x/320-np.asarray(d)))<1e-10
    dist=np.array([0],dtype=np.int64)
    for v in x:dist=np.concatenate((dist+v,dist-v))
    return float(np.mean(np.abs(dist)>=abs(x.sum())))
def inference(cases,seeds):
    by={(r["seed"],r["arm"]):r for r in cases}
    metrics={}
    for arm in CFG["arms"]:
        metrics[arm]={}
        for name in ("semantic_exact","canonical_exact","valid_parse","semantic_agreement","aligned","mean_bits","message_entropy_bits"):
            metrics[arm][name]=float(np.mean([by[s,arm]["splits"][q][name] for s in seeds for q in HOLDOUT]))
        metrics[arm]["per_split_semantic"]={q:float(np.mean([by[s,arm]["splits"][q]["semantic_exact"] for s in seeds])) for q in ("train","dev",*HOLDOUT,"alias_diagnostic")}
    contrasts=[]
    for i,(a,b) in enumerate(CFG["primary"]["contrasts"]):
        d=np.array([np.mean([by[s,a]["splits"][q]["semantic_exact"]-by[s,b]["splits"][q]["semantic_exact"] for q in HOLDOUT]) for s in seeds])
        boot=np.random.default_rng(7190+i).choice(d,size=(10000,len(d)),replace=True).mean(1)
        contrasts.append({"a":a,"b":b,"delta_pp":float(100*d.mean()),"ci_pp":(100*np.percentile(boot,[2.5,97.5])).tolist(),
                          "p":paired_signflip(d),"seed_deltas_pp":(100*d).tolist()})
    order=sorted(range(len(contrasts)),key=lambda i:contrasts[i]["p"])
    last=0.
    for rank,i in enumerate(order):
        last=max(last,min(1.,contrasts[i]["p"]*(len(order)-rank)))
        c=contrasts[i];c["holm_p"]=last;c["supported"]=bool(c["delta_pp"]>=5 and c["ci_pp"][0]>0 and last<.05)
    return {"arm_heldout":metrics,"primary_contrasts":contrasts}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--phase",choices=["pilot","confirm"],required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    raw=a.dataset.read_bytes();assert hashlib.sha256(raw).hexdigest()==CFG["dataset_sha256"]
    d=json.loads(raw);rows=d["records"]+d["aliases"]
    cases=json.loads((a.out/"cases.json").read_text())
    meta=json.loads((a.out/"metadata.json").read_text())
    assert tuple(meta["tokens"])==TOKENS and meta["wire"]["bits_per_symbol"]==3 and meta["wire"]["clean_equals_received"] is True
    assert meta["dataset_sha256"]==CFG["dataset_sha256"] and meta["phase"]==a.phase
    seeds=CFG[a.phase+"_seeds"]
    assert {(c["seed"],c["arm"]) for c in cases}==set(itertools.product(seeds,CFG["arms"]))
    assert len(cases)==len(seeds)*len(CFG["arms"])
    train_ids=[i for i,r in enumerate(rows) if r["split"]=="train"]
    totals=Counter()
    for c in cases:
        seed,arm=c["seed"],c["arm"]
        stem=f"{seed}_{arm}";learned=arm.startswith(("fixed","variable"));assisted=arm.endswith("assisted")
        assert c==json.loads((a.out/(stem+"_summary.json")).read_text())
        tr=read_events(a.out/(stem+"_train.jsonl.gz"));ev=read_events(a.out/(stem+"_eval.jsonl.gz"))
        expected_n=CFG["training"]["steps"]*CFG["training"]["batch"]
        assert len(tr)==expected_n==c["training_events"]
        assert len(ev)==len(rows)
        rng=random.Random(seed*100+24)
        wirebits=feedback=supervision=0
        for i,m,pred,q,ce in tr:
            assert i==rng.choice(train_ids) and wire_ok(m,arm)
            wirebits+=3*len(m)
            target=[ID[t] for t in rows[i]["observation"]]+[EOS]
            if assisted:
                assert pred is None and ce is not None and math.isfinite(ce) and ce>=0
                supervision+=5*len(target)
                if learned:
                    expected=quantize(np.exp(-np.float32(ce)))
                    if q!=expected:
                        # Different libm rounding only at quantizer midpoint.
                        z=255*math.exp(-ce)
                        assert abs(z-(math.floor(z)+.5))<1e-5 and abs(q-expected)==1
                        totals["quantizer_midpoint_ties"]+=1
                    feedback+=8
                else: assert q is None
            else:
                assert ce is None and prediction_ok(pred)
                frac=np.float32(sum(x==y for x,y in zip(pred,target)))/np.float32(max(len(pred),len(target)))
                expected=quantize((frac+np.float32(pred==target))*np.float32(.5))
                assert q==expected
                feedback+=16
            totals["training_wire_audits"]+=1
        assert (wirebits,feedback,supervision)==(c["training_wire_bits"],c["feedback_bits"],c["supervision_bits"])
        assert [x[0] for x in ev]==list(range(len(rows)))
        assert all(wire_ok(m,arm) and prediction_ok(p) for _,m,p in ev)
        with np.load(a.out/(stem+"_weights.npz"),allow_pickle=False) as w:
            assert all(np.isfinite(w[k]).all() for k in w.files)
            assert sum(w[k].size for k in w.files if k.startswith("s_"))==c["params_sender"]
            assert sum(w[k].size for k in w.files if k.startswith("r_"))==c["params_receiver"]
            if learned:
                ref=reference(w,"s_",[[ID[t] for t in row["observation"]] for row in rows],8,0 if arm.startswith("variable") else None,8,9)
                assert ref==[m for _,m,_ in ev],(stem,"sender replay")
                totals["sender_frozen_replays"]+=len(rows)
            rp=reference(w,"r_",[m for _,m,_ in ev],26,EOS,PAD,BOS)
            assert rp==[p for _,_,p in ev],(stem,"receiver replay")
            totals["receiver_frozen_replays"]+=len(rows)
        groups={}
        for i,m,p in ev:groups.setdefault(rows[i]["split"],[]).append((m,score(rows[i],p)))
        for s,rs in groups.items():
            n=len(rs);freq=Counter(tuple(m) for m,_ in rs)
            actual=dict(zip(("valid_parse","canonical_exact","semantic_exact","semantic_agreement","aligned"),np.array([v for _,v in rs]).mean(0)))
            actual.update({"n":n,"mean_bits":3*sum(len(m) for m,_ in rs)/n,
                           "distinct_messages":len(freq),"message_entropy_bits":-sum(v/n*math.log2(v/n) for v in freq.values())})
            for k,val in actual.items():
                assert abs(c["splits"][s][k]-val)<1e-9,(stem,s,k)
                totals["metric_comparisons"]+=1
        totals["frozen_wire_audits"]+=len(ev)
    for m,arm in [([0,2],"variable_reward"),([1],"variable_reward"),([],"variable_reward"),([8]*8,"fixed_reward"),([1]*7,"fixed_reward"),([0],"no_channel_assisted"),([1]*9,"variable_reward")]:
        assert not wire_ok(m,arm)
    result={"phase":a.phase,"result":"PASS","cases":len(cases),"checks":dict(totals),"malformed_wire_rejections":7,
            "inference":inference(cases,seeds),"scope":"independent NumPy GRU frozen greedy replay, independent prefix stack semantics and reward/wire accounting; not independent full optimizer trajectory, process sandbox or external replication"}
    (a.out/"verification.json").write_text(json.dumps(result,sort_keys=True,allow_nan=False,indent=2)+"\n")
    print("N1_VERIFY "+json.dumps(result,sort_keys=True),flush=True)
if __name__=="__main__":main()
