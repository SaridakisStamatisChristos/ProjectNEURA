"""N2: prospective model-assisted discrete composition experiment.
Hard categorical wire at forward time; gradients across wire only in learned arms.
Task AST structure is supplied to the tree encoder, not to the message alphabet.
"""
import argparse, hashlib, json, gzip, math, random, time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import n0_environment as env

ROOT=Path(__file__).parent
CFG=json.loads((ROOT/"n2_protocol.json").read_text())
TOKENS=tuple(env.SIGNATURES)+tuple(x for v in env.LEAVES.values() for x in v)
TID={t:i for i,t in enumerate(TOKENS)}
EOS=len(TOKENS); PAD=EOS+1; BOS=EOS+2
E=32; H=64; CAP=8; A=8; W=25; O=26
LEARNED=("recurrent","attention","tree")

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
def gen(seed): return torch.Generator(device="cpu").manual_seed(seed)
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def data_load(path):
    assert sha(path)==CFG["dataset_sha256"],"N0 dataset digest changed"
    data=json.loads(path.read_text())
    rows=data["records"]+data["aliases"]
    obs=[]; lengths=[]; children=[]; targets=[]
    for r in rows:
        toks=r["observation"]; ids=[TID[t] for t in toks]
        ch=[[-1]*3 for _ in range(W)]
        def visit(i):
            start=i; s=toks[i];i+=1
            if s in env.SIGNATURES:
                for j,_ in enumerate(env.SIGNATURES[s][1]):
                    ch[start][j]=i;i=visit(i)
            return i
        assert visit(0)==len(ids)
        obs.append(ids+[PAD]*(W-len(ids)));lengths.append(len(ids))
        children.append(ch);targets.append(ids+[EOS]+[PAD]*(O-len(ids)-1))
    return rows,torch.tensor(obs),torch.tensor(lengths),torch.tensor(children),torch.tensor(targets)

class Sender(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.emb=nn.Embedding(PAD+1,E,padding_idx=PAD)
        if arm=="recurrent": self.gru=nn.GRU(E,H,batch_first=True)
        elif arm=="attention":
            self.proj=nn.Linear(E,H);self.pos=nn.Parameter(torch.randn(W,H)*.02)
            self.attn=nn.TransformerEncoderLayer(H,4,dim_feedforward=128,dropout=0,batch_first=True)
        elif arm=="tree":
            self.leaf=nn.Linear(E,H)
            self.compose=nn.Linear(E+3*H,H)
        else: raise ValueError(arm)
        self.head=nn.Linear(H,CAP*A)
    def forward(self,x,l,ch):
        e=self.emb(x)
        if self.arm=="recurrent":
            seq,_=self.gru(e); h=seq[torch.arange(len(x)),l-1]
        elif self.arm=="attention":
            mask=x==PAD
            seq=self.attn(self.proj(e)+self.pos,src_key_padding_mask=mask)
            h=(seq*(~mask).unsqueeze(-1)).sum(1)/l.unsqueeze(1)
        else:
            leaf=torch.tanh(self.leaf(e));h=leaf
            indices=ch.clamp(min=0)
            b=torch.arange(len(x))[:,None,None]
            for _ in range(5):
                c=h[b,indices]*(ch>=0).unsqueeze(-1)
                new=torch.tanh(self.compose(torch.cat((e,c.flatten(2)),2)))
                h=torch.where((ch[:,:,0]>=0).unsqueeze(-1),new,leaf)
            h=h[:,0]
        return self.head(h).reshape(-1,CAP,A)

class Receiver(nn.Module):
    def __init__(self):
        super().__init__()
        self.init=nn.Linear(CAP*A,H);self.emb=nn.Embedding(BOS+1,E)
        self.gru=nn.GRU(E,H,batch_first=True);self.head=nn.Linear(H,EOS+1)
    def initial(self,wire): return torch.tanh(self.init(wire.flatten(1))).unsqueeze(0)
    def teacher(self,wire,y):
        prev=torch.cat((torch.full((len(y),1),BOS,dtype=torch.long),y[:,:-1]),1)
        h,_=self.gru(self.emb(prev),self.initial(wire))
        return F.cross_entropy(self.head(h).transpose(1,2),y,ignore_index=PAD)
    def decode(self,wire):
        h=self.initial(wire);prev=torch.full((len(wire),1),BOS,dtype=torch.long)
        seq=[];active=torch.ones(len(wire),dtype=torch.bool)
        for _ in range(O):
            z,h=self.gru(self.emb(prev),h);a=self.head(z[:,0]).argmax(1)
            seq.append(torch.where(active,a,PAD));active=active&(a!=EOS);prev=a[:,None]
        return torch.stack(seq,1)

def codebook(train,seed,n):
    rng=random.Random(seed*100+33)
    codes=rng.sample(range(1,A**CAP),len(train))
    table=torch.zeros(n,CAP,dtype=torch.long)
    for i,c in zip(train,codes):
        table[i]=torch.tensor([(c//A**j)%A for j in range(CAP)])
    return table

def wire_for(arm,sender,x,l,ch,idx,table,rng,training):
    if arm in LEARNED:
        logits=sender(x,l,ch)
        if training:
            u=torch.rand(logits.shape,generator=rng).clamp(1e-6,1-1e-6)
            soft=((logits-torch.log(-torch.log(u)))/CFG["training"]["temperature"]).softmax(-1)
            ids=soft.argmax(-1);hard=F.one_hot(ids,A).float()
            return hard+(soft-soft.detach()),ids
        ids=logits.argmax(-1)
    elif arm=="holistic":ids=table[idx]
    elif arm=="random":ids=torch.randint(A,(len(x),CAP),generator=rng)
    elif arm=="no_channel":return torch.zeros(len(x),CAP,A),torch.empty(len(x),0,dtype=torch.long)
    else: raise ValueError(arm)
    return F.one_hot(ids,A).float(),ids

def pred_lists(t): return [[int(v) for v in row if v!=PAD] for row in t.tolist()]
def score(row,ids):
    if not ids or ids[-1]!=EOS or EOS in ids[:-1]:return (0,0,0,0.)
    try:
        toks=[TOKENS[i] for i in ids[:-1]]
        def visit(i):
            t=toks[i];i+=1
            if t not in env.SIGNATURES:return t,i
            cs=[]
            for _ in env.SIGNATURES[t][1]:
                a,i=visit(i);cs.append(a)
            return (t,*cs),i
        t,end=visit(0)
        if end!=len(toks):return (0,0,0,0.)
        t=env.canonical(t);canonical=int(env.encode(t)==env.encode(row["tree"]))
        if env.kind(t)!=row["type"]:return (1,canonical,0,0.)
        v=env.denotation(t);truth=bytes.fromhex(row["denotation"])
        return (1,canonical,int(v==truth),sum(a==b for a,b in zip(v,truth))/len(v))
    except (ValueError,TypeError,IndexError,RecursionError):return (0,0,0,0.)

def summarize(rows,events):
    out={}
    for split in sorted(set(r["split"] for r in rows)):
        es=[e for e in events if rows[e[0]]["split"]==split]
        a=np.array([score(rows[i],p) for i,m,p in es]).mean(0)
        f=Counter(tuple(m) for _,m,_ in es);n=len(es)
        out[split]={"n":n,"valid_parse":a[0],"canonical_exact":a[1],"semantic_exact":a[2],"semantic_agreement":a[3],"wire_bits":3*sum(len(m) for _,m,_ in es)/n,"distinct_messages":len(f),"message_entropy":-sum(c/n*math.log2(c/n) for c in f.values())}
    return out

def event(f,x): f.write(json.dumps(x,separators=(",",":"),allow_nan=False)+"\n")

def train_case(data,seed,arm,out):
    rows,x,l,ch,y=data;start=time.perf_counter()
    train=[i for i,r in enumerate(rows) if r["split"]=="train"]
    table=codebook(train,seed,len(rows))
    torch.manual_seed(seed*100+11);s=Sender(arm) if arm in LEARNED else None
    torch.manual_seed(seed*100+12);r=Receiver()
    params=list(r.parameters())+(list(s.parameters()) if s else [])
    opt=torch.optim.Adam(params,lr=CFG["training"]["lr"])
    rng=gen(seed*100+21);b_rng=random.Random(seed*100+24)
    stem=f"{seed}_{arm}";steps=CFG["training"]["steps"];batch=CFG["training"]["batch"]
    curve=[];supervision=0;bits=0
    with gzip.open(out/(stem+"_train.jsonl.gz"),"wt") as f:
        for step in range(steps):
            idx=[b_rng.choice(train) for _ in range(batch)]
            wire,msg=wire_for(arm,s,x[idx],l[idx],ch[idx],idx,table,rng,True)
            loss=r.teacher(wire,y[idx]);opt.zero_grad(set_to_none=True);loss.backward()
            norm=nn.utils.clip_grad_norm_(params,CFG["training"]["gradient_clip"])
            if not torch.isfinite(norm) or not torch.isfinite(loss):raise RuntimeError("nonfinite training")
            opt.step();supervision+=5*int((y[idx]!=PAD).sum());bits+=3*msg.numel()
            event(f,[step,idx,msg.tolist(),float(loss.detach())])
            if (step+1)%60==0:curve.append([step+1,float(loss.detach())])
    if s:s.eval()
    r.eval();events=[];interventions=[];erng=gen(seed*100+25)
    with torch.no_grad():
        for i in range(0,len(rows),64):
            idx=list(range(i,min(i+64,len(rows))))
            w,m=wire_for(arm,s,x[idx],l[idx],ch[idx],idx,table,erng,False)
            events.extend([j,msg,p] for j,msg,p in zip(idx,m.tolist(),pred_lists(r.decode(w))))
        if arm!="no_channel":
            for split in ("composition","shape","depth4","depth5"):
                inds=[i for i,row in enumerate(rows) if row["split"]==split]
                for i,donor in zip(inds,inds[1:]+inds[:1]):
                    m=events[i][1];d=events[donor][1]
                    variants=[d]+[m[:j]+[(m[j]+1)%A]+m[j+1:] for j in range(CAP)]
                    w=F.one_hot(torch.tensor(variants),A).float()
                    pp=pred_lists(r.decode(w))
                    interventions.append([i,donor,variants,pp])
    with gzip.open(out/(stem+"_eval.jsonl.gz"),"wt") as f:
        for e in events:event(f,e)
    with gzip.open(out/(stem+"_interventions.jsonl.gz"),"wt") as f:
        for e in interventions:event(f,e)
    torch.save({"sender":s.state_dict() if s else None,"receiver":r.state_dict()},out/(stem+"_weights.pt"))
    result={"seed":seed,"arm":arm,"training_events":steps*batch,"training_wire_bits":bits,"supervision_bits":supervision,"params_sender":sum(p.numel() for p in s.parameters()) if s else 0,"params_receiver":sum(p.numel() for p in r.parameters()),"seconds":time.perf_counter()-start,"loss_curve":curve,"metrics":summarize(rows,events),"intervention_rows":len(interventions)}
    dump(out/(stem+"_summary.json"),result);print("N2_CASE "+json.dumps(result,allow_nan=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--phase",choices=["pilot","confirm"],required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--dataset",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    assert a.seed in CFG[a.phase+"_seeds"]
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);a.out.mkdir(parents=True,exist_ok=True)
    data=data_load(a.dataset)
    for arm in CFG["arms"]:train_case(data,a.seed,arm,a.out)
if __name__=="__main__":main()
