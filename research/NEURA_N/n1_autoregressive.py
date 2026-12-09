"""N1: actual learned autoregressive discrete signals and prefix reconstruction.
Trusted single process; separate policies, RNGs, optimizers and detached wire.
The environment computes scalar reward; assisted arms disclose receiver labels.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import n0_environment as env

ROOT=Path(__file__).parent
CFG=json.loads((ROOT/"n1_protocol.json").read_text())
TOKENS=tuple(env.SIGNATURES)+tuple(x for v in env.LEAVES.values() for x in v)
TID={x:i for i,x in enumerate(TOKENS)}
EOS=len(TOKENS); PAD=EOS+1; BOS=EOS+2
WIRE_PAD=8; WIRE_BOS=9; CAP=8; OUT_CAP=26
E=CFG["model"]["embedding"]; H=CFG["model"]["hidden"]

class Agent(nn.Module):
    def __init__(self,in_vocab,out_vocab,pad,bos):
        super().__init__()
        self.in_emb=nn.Embedding(in_vocab,E)
        self.enc=nn.GRU(E,H,batch_first=True)
        self.out_emb=nn.Embedding(out_vocab+2,E)
        self.dec=nn.GRUCell(E,H)
        self.head=nn.Linear(H,out_vocab)
        self.pad=pad;self.bos=bos
    def encode(self,x,length):
        hs,_=self.enc(self.in_emb(x))
        h=hs[torch.arange(x.shape[0]),(length-1).clamp(min=0)]
        return h*(length>0).float()[:,None]
    def rollout(self,x,length,cap,eos,rng=None):
        h=self.encode(x,length)
        prev=torch.full((x.shape[0],),self.bos,dtype=torch.long)
        active=torch.ones(x.shape[0],dtype=torch.bool)
        seq=[];lp=[]
        for _ in range(cap):
            h=self.dec(self.out_emb(prev),h)
            logits=self.head(h)
            probs=F.log_softmax(logits,dim=1)
            a=logits.argmax(1) if rng is None else torch.multinomial(probs.exp(),1,generator=rng).squeeze(1)
            lp.append(probs.gather(1,a[:,None]).squeeze(1)*active.float())
            sent=torch.where(active,a,self.pad)
            seq.append(sent)
            if eos is not None:
                active=active&(a!=eos)
            prev=sent
        seq=torch.stack(seq,1)
        return seq,(seq!=self.pad).sum(1),torch.stack(lp,1).sum(1)
    def teacher(self,x,length,target):
        h=self.encode(x,length)
        prev=torch.full((x.shape[0],),self.bos,dtype=torch.long)
        logits=[]
        for j in range(int((target!=self.pad).sum(1).max())):
            h=self.dec(self.out_emb(prev),h)
            logits.append(self.head(h))
            prev=target[:,j]
        z=torch.stack(logits,1)
        y=target[:,:z.shape[1]]
        loss=F.cross_entropy(z.transpose(1,2),y,reduction="none",ignore_index=self.pad)
        return loss.sum(1)/(y!=self.pad).sum(1)

def gen(seed):
    return torch.Generator(device="cpu").manual_seed(seed)

def fixed_matrix(xs,width,pad):
    return torch.tensor([list(x)+[pad]*(width-len(x)) for x in xs],dtype=torch.long)

def tensors(rows):
    x=[[TID[t] for t in r["observation"]] for r in rows]
    return fixed_matrix(x,25,PAD),torch.tensor(list(map(len,x))),fixed_matrix([v+[EOS] for v in x],26,PAD)

def lists(x,length):
    return [v[:n] for v,n in zip(x.detach().tolist(),length.tolist())]

def validate_wire(wire,arm):
    for seq in wire:
        assert all(type(x) is int and 0<=x<8 for x in seq)
        if arm.startswith("variable"):
            assert 1<=len(seq)<=CAP
            assert 0 not in seq[:-1] and (seq[-1]==0 or len(seq)==CAP)
        elif arm.startswith("no_channel"):
            assert not seq
        else:
            assert len(seq)==CAP

def quantize(x):
    return (x.detach().clamp(0,1)*255).round().to(torch.int64)

def scalar_reward(pred,target):
    # This is environment-only code. Agent learners receive just quantized scalar.
    p=pred!=PAD; t=target!=PAD
    den=torch.maximum(p.sum(1),t.sum(1)).clamp(min=1)
    fraction=((pred==target)&t).sum(1)/den
    exact=(pred==target).all(1).float()
    return quantize((fraction+exact)*0.5)

def pg_update(agent,opt,logp,reward):
    r=reward.float()/255
    baseline=(r.sum()-r)/(len(r)-1)
    loss=-(logp*(r-baseline)).mean()
    opt.zero_grad(set_to_none=True);loss.backward()
    norm=nn.utils.clip_grad_norm_(agent.parameters(),CFG["training"]["gradient_clip"])
    if not torch.isfinite(norm): raise RuntimeError("nonfinite policy gradient")
    opt.step()

def receiver_update(agent,opt,ce):
    opt.zero_grad(set_to_none=True);ce.mean().backward()
    norm=nn.utils.clip_grad_norm_(agent.parameters(),CFG["training"]["gradient_clip"])
    if not torch.isfinite(norm): raise RuntimeError("nonfinite receiver gradient")
    opt.step()

def parse_recursive(ids):
    if not ids or ids[-1]!=EOS or EOS in ids[:-1]: return None
    symbols=[TOKENS[x] for x in ids[:-1]]
    def get(i):
        if i>=len(symbols): raise ValueError("truncated")
        s=symbols[i]
        if s not in env.SIGNATURES: return s,i+1
        args=[];i+=1
        for _ in env.SIGNATURES[s][1]:
            x,i=get(i);args.append(x)
        return (s,*args),i
    try:
        tree,end=get(0)
        if end!=len(symbols): return None
        return env.canonical(tree)
    except (ValueError,TypeError,IndexError,RecursionError): return None

def score(row,ids):
    truth=row["observation"]
    target=[TID[t] for t in truth]+[EOS]
    aligned=sum(a==b for a,b in zip(ids,target))/max(len(ids),len(target))
    tree=parse_recursive(ids)
    if tree is None: return (0,0,0,0.,aligned)
    canonical=int(env.encode(tree)==env.encode(row["tree"]))
    if env.kind(tree)!=row["type"]: return (1,canonical,0,0.,aligned)
    predicted=env.denotation(tree);target=bytes.fromhex(row["denotation"])
    exact=int(predicted==target)
    agree=sum(a==b for a,b in zip(predicted,target))/len(target)
    return (1,canonical,exact,agree,aligned)

def summarize(rows,events):
    groups={}
    for i,msg,pred in events:
        row=rows[i]
        groups.setdefault(row["split"],[]).append((msg,score(row,pred)))
    out={}
    for split,rs in groups.items():
        n=len(rs);freq=Counter(tuple(m) for m,_ in rs)
        s=np.asarray([a for _,a in rs],dtype=np.float64).mean(0)
        out[split]={"n":n,"valid_parse":s[0],"canonical_exact":s[1],"semantic_exact":s[2],
                    "semantic_agreement":s[3],"aligned":s[4],"mean_bits":3*sum(len(m) for m,_ in rs)/n,
                    "distinct_messages":len(freq),"message_entropy_bits":-sum(c/n*math.log2(c/n) for c in freq.values())}
    return out

def write_event(f,x):
    f.write(json.dumps(x,separators=(",",":"),allow_nan=False)+"\n")

def train_case(rows,seed,arm,out):
    start=time.perf_counter()
    assisted=arm.endswith("assisted")
    variable=arm.startswith("variable")
    learned=arm.startswith(("fixed","variable"))
    random_control=arm.startswith("random")
    src,src_l,target=tensors(rows)
    train_ids=[i for i,r in enumerate(rows) if r["split"]=="train"]
    torch.manual_seed(seed*100+11)
    sender=Agent(PAD+1,8,WIRE_PAD,WIRE_BOS) if learned else None
    torch.manual_seed(seed*100+12)
    receiver=Agent(9,EOS+1,PAD,BOS)
    srng=gen(seed*100+21);rrng=gen(seed*100+22);crng=gen(seed*100+23)
    batch_rng=random.Random(seed*100+24)
    opt_r=torch.optim.Adam(receiver.parameters(),lr=CFG["training"]["learning_rate"])
    opt_s=torch.optim.Adam(sender.parameters(),lr=CFG["training"]["learning_rate"]) if learned else None
    stem=f"{seed}_{arm}"
    tr_count=0;bits=0;feedback_bits=0;supervision_bits=0
    curves=[]
    with gzip.open(out/(stem+"_train.jsonl.gz"),"wt",encoding="utf-8") as f:
        for step in range(CFG["training"]["steps"]):
            idx=[batch_rng.choice(train_ids) for _ in range(CFG["training"]["batch"])]
            x,l,y=src[idx],src_l[idx],target[idx]
            if learned:
                msg,ml,slp=sender.rollout(x,l,CAP,0 if variable else None,srng)
            elif random_control:
                msg=torch.randint(8,(len(idx),CAP),generator=crng)
                ml=torch.full((len(idx),),CAP,dtype=torch.long)
            else:
                msg=torch.full((len(idx),1),WIRE_PAD,dtype=torch.long)
                ml=torch.zeros(len(idx),dtype=torch.long)
            msg=msg.detach().clone();ml=ml.detach().clone()
            wire=lists(msg,ml)
            validate_wire(wire,arm)
            bits+=3*sum(map(len,wire))
            if assisted:
                ce=receiver.teacher(msg,ml,y)
                reward=quantize((-ce).exp())
                ce_rows=ce.detach().tolist()
                receiver_update(receiver,opt_r,ce)
                supervision_bits+=5*int((y!=PAD).sum())
                preds=[None]*len(idx)
                if learned: feedback_bits+=8*len(idx)
            else:
                pred,pl,rlp=receiver.rollout(msg,ml,OUT_CAP,EOS,rrng)
                reward=scalar_reward(pred.detach(),y)
                ce_rows=[None]*len(idx)
                preds=lists(pred,pl)
                pg_update(receiver,opt_r,rlp,reward)
                feedback_bits+=16*len(idx)
            if learned:
                pg_update(sender,opt_s,slp,reward)
            vals=reward.tolist()
            for j,i in enumerate(idx):
                # Ordered row index is observer-only episode ID. clean=received;
                # no transmitted padding or extra framing; channel provenance in metadata.
                write_event(f,[i,wire[j],preds[j],vals[j] if learned else None,ce_rows[j]])
                tr_count+=1
            if (step+1)%12==0:
                curves.append({"step":step+1,"batch_mean_scalar":sum(vals)/(255*len(vals))})
    # Frozen evaluation uses greedy decoding; random control is independently seeded.
    evalrng=gen(seed*100+25);events=[]
    receiver.eval()
    if learned: sender.eval()
    with torch.no_grad():
        for i in range(0,len(rows),64):
            j=min(i+64,len(rows));n=j-i
            if learned:
                msg,ml,_=sender.rollout(src[i:j],src_l[i:j],CAP,0 if variable else None)
            elif random_control:
                msg=torch.randint(8,(n,CAP),generator=evalrng);ml=torch.full((n,),CAP,dtype=torch.long)
            else:
                msg=torch.full((n,1),WIRE_PAD,dtype=torch.long);ml=torch.zeros(n,dtype=torch.long)
            validate_wire(lists(msg,ml),arm)
            pred,pl,_=receiver.rollout(msg,ml,OUT_CAP,EOS)
            events.extend([k,m,p] for k,m,p in zip(range(i,j),lists(msg,ml),lists(pred,pl)))
    with gzip.open(out/(stem+"_eval.jsonl.gz"),"wt",encoding="utf-8") as f:
        for event in events: write_event(f,event)
    weights={"r_"+k:v.detach().numpy() for k,v in receiver.state_dict().items()}
    if learned: weights.update({"s_"+k:v.detach().numpy() for k,v in sender.state_dict().items()})
    np.savez_compressed(out/(stem+"_weights.npz"),**weights)
    result={"seed":seed,"arm":arm,"training_events":tr_count,"training_wire_bits":bits,
            "feedback_bits":feedback_bits,"supervision_bits":supervision_bits,
            "params_sender":sum(p.numel() for p in sender.parameters()) if learned else 0,
            "params_receiver":sum(p.numel() for p in receiver.parameters()),
            "duration_seconds":time.perf_counter()-start,"curves":curves,"splits":summarize(rows,events)}
    (out/(stem+"_summary.json")).write_text(json.dumps(result,sort_keys=True,allow_nan=False)+"\n")
    print("N1_CASE "+json.dumps({"seed":seed,"arm":arm,"heldout":sum(result["splits"][s]["semantic_exact"] for s in ("composition","shape","depth4","depth5"))/4,
             "mean_bits":sum(result["splits"][s]["mean_bits"] for s in ("composition","shape","depth4","depth5"))/4,
             "seconds":result["duration_seconds"]},sort_keys=True),flush=True)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--phase",choices=["pilot","confirm"],required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    raw=args.dataset.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=CFG["dataset_sha256"]: raise RuntimeError("N0 dataset digest drift")
    d=json.loads(raw);rows=d["records"]+d["aliases"]
    args.out.mkdir(parents=True,exist_ok=True)
    seeds=CFG[args.phase+"_seeds"]
    results=[]
    for seed in seeds:
        for arm in CFG["arms"]:
            results.append(train_case(rows,seed,arm,args.out))
    (args.out/"cases.json").write_text(json.dumps(results,sort_keys=True,allow_nan=False)+"\n")
    meta={"phase":args.phase,"dataset_sha256":CFG["dataset_sha256"],"tokens":TOKENS,
          "wire":{"sender":"Alpha","receiver":"Beta","direction":"A>B","turn":0,"episode":"line index per case",
                  "sequence":"line index","alphabet":8,"bits_per_symbol":3,"clean_equals_received":True,
                  "channel":"clean discrete","corruption_mask":"all false","framing":"EOS or cap; no transmitted padding",
                  "train_rng":"seed*100+21 sender, +22 receiver, +23 random control, +24 environment batch",
                  "evaluation_rng":"greedy learned or seed*100+25 random control",
                  "train_schema":["observer_row_index","clean_and_received_symbols","sampled_prefix_or_null","uint8_scalar_or_null","assisted_ce_or_null"],
                  "eval_schema":["observer_row_index","clean_and_received_symbols","greedy_prefix"]},
          "versions":{"torch":torch.__version__,"numpy":np.__version__},"cases":len(results)}
    (args.out/"metadata.json").write_text(json.dumps(meta,sort_keys=True,indent=2)+"\n")
    print("N1_TRAIN "+json.dumps({"phase":args.phase,"cases":len(results),
          "train_events":sum(x["training_events"] for x in results),
          "eval_events":len(results)*len(rows)},sort_keys=True),flush=True)
if __name__=="__main__": main()
