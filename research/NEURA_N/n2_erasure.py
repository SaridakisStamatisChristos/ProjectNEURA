"""True constant-symbol position ablation on frozen held-out messages.
Separate from the invertible +1 perturbations in the pilot. No fitting."""
import argparse,gzip,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import n2_composition as m
import verify_n2 as v

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);p.add_argument("--dataset",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    rows,*_=m.data_load(a.dataset);assert a.seed in m.CFG["confirm_seeds"]
    held=[i for i,r in enumerate(rows) if r["split"] in ("composition","shape","depth4","depth5")]
    result=[]
    for arm in m.CFG["arms"]:
        if arm=="no_channel":continue
        stem=f"{a.seed}_{arm}";events=v.read(a.out/(stem+"_eval.jsonl.gz"))
        r=m.Receiver();weights=torch.load(a.out/(stem+"_weights.pt"),map_location="cpu",weights_only=True);r.load_state_dict(weights["receiver"]);r.eval()
        records=[]
        for j in range(m.CAP):
            with gzip.open(a.out/(stem+f"_erase_{j}.jsonl.gz"),"wt") as f,torch.no_grad():
                correct=[];changed=0
                for off in range(0,len(held),64):
                    inds=held[off:off+64];msgs=[events[i][1].copy() for i in inds]
                    for w in msgs:changed+=int(w[j]!=0);w[j]=0
                    pred=m.pred_lists(r.decode(F.one_hot(torch.tensor(msgs),m.A).float()))
                    for i,w,predicted in zip(inds,msgs,pred):
                        original=events[i][1];assert w[j]==0 and all(w[k]==original[k] for k in range(m.CAP) if k!=j)
                        s=v.score(rows[i],predicted);assert np.allclose(s,m.score(rows[i],predicted),rtol=0,atol=1e-12)
                        correct.append(s[2]);m.event(f,[i,w,predicted])
                records.append({"position":j,"exact_semantic":sum(correct)/len(held),"cases":len(held),"changed_messages":changed})
        result.append({"seed":a.seed,"arm":arm,"positions":records,"scope":"fixed zero symbol, no retraining"})
    m.dump(a.out/"erasure.json",result);print("N2_ERASURE "+json.dumps(result),flush=True)
if __name__=="__main__":main()
