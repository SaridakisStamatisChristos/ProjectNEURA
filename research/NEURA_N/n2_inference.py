"""N2 frozen seed-level analysis. No test-dependent choice or seed exclusions."""
import argparse,json,math
from pathlib import Path
from collections import Counter
import numpy as np
import n2_composition as m

def exact_signflip(d):
    # Integer count differences in 160 held-out examples. Exact multiplicities.
    dist=Counter({0:1})
    for x in d:
        nxt=Counter()
        for k,n in dist.items():nxt[k+x]+=n;nxt[k-x]+=n
        dist=nxt
    obs=abs(sum(d));return sum(n for k,n in dist.items() if abs(k)>=obs)/2**len(d)

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    cases=[];erasures=[]
    for f in sorted(a.root.rglob("verification.json")):cases.extend(json.loads(f.read_text()))
    for f in sorted(a.root.rglob("erasure.json")):erasures.extend(json.loads(f.read_text()))
    seeds=m.CFG["confirm_seeds"];arms=m.CFG["arms"]
    keys={(s,b) for s in seeds for b in arms};lookup={(c["seed"],c["arm"]):c for c in cases}
    assert len(cases)==len(keys) and set(lookup)==keys and all(c["result"]=="PASS" for c in cases)
    assert len(erasures)==len(seeds)*(len(arms)-1) and {(c["seed"],c["arm"]) for c in erasures}=={(s,b) for s in seeds for b in arms if b!="no_channel"}
    assert all([p["position"] for p in c["positions"]]==list(range(8)) and all(p["cases"]==320 for p in c["positions"]) for c in erasures)
    def count(s,b):
        x=lookup[s,b]["metrics"];assert x["composition"]["n"]==80 and x["shape"]["n"]==80
        n=80*(x["composition"]["semantic_exact"]+x["shape"]["semantic_exact"]);assert abs(n-round(n))<1e-8
        return round(n)
    armstats={}
    for b in arms:
        armstats[b]={"primary":sum(count(s,b) for s in seeds)/(160*len(seeds)),"per_seed_counts":[count(s,b) for s in seeds],"mean_metrics":{split:{k:float(np.mean([lookup[s,b]["metrics"][split][k] for s in seeds])) for k in ("semantic_exact","canonical_exact","semantic_agreement","valid_parse","wire_bits","distinct_messages","message_entropy")} for split in ("train","dev","composition","shape","depth4","depth5","alias_diagnostic")},"mean_intervention_accuracy":None if b=="no_channel" else np.asarray([lookup[s,b]["intervention_accuracy"] for s in seeds]).mean(0).tolist(),"mean_params_sender":float(np.mean([lookup[s,b]["params_sender"] for s in seeds])),"mean_params_receiver":float(np.mean([lookup[s,b]["params_receiver"] for s in seeds])),"mean_seconds":float(np.mean([lookup[s,b]["seconds"] for s in seeds]))}
    contrasts=[];rng=np.random.default_rng(678901)
    for x,y in m.CFG["primary"]["contrasts"]:
        d=[count(s,x)-count(s,y) for s in seeds];delta=np.asarray(d)/160
        boot=delta[rng.integers(len(seeds),size=(10000,len(seeds)))].mean(1)
        contrasts.append({"a":x,"b":y,"delta":float(delta.mean()),"ci95":np.quantile(boot,[.025,.975]).tolist(),"p":exact_signflip(d),"seed_count_differences":d})
    prev=0
    for j,c in enumerate(sorted(contrasts,key=lambda x:x["p"])):
        prev=max(prev,min(1.,c["p"]*(len(contrasts)-j)));c["holm_p"]=prev
        c["supported"]=bool(c["delta"]>=.05 and c["ci95"][0]>0 and c["holm_p"]<.05)
    result={"schema":1,"cases":len(cases),"seed_count":len(seeds),"training_events":sum(c["training_events"] for c in cases),"frozen_replays":sum(c["frozen_replays"] for c in cases),"intervention_replays":sum(c["intervention_replays"] for c in cases),"erasure_cases":sum(p["cases"] for c in erasures for p in c["positions"]),"armstats":armstats,"contrasts":contrasts,"above_random_and_no_channel":armstats["tree"]["primary"]>max(armstats[b]["primary"] for b in ("random","no_channel")),"scope":"Scientific inference limited to fixed finite N0 dataset, supervised model-assisted architecture and budget. Causal reuse requires separate interpretation of interventions; numerical contrast alone is insufficient."}
    a.out.mkdir(parents=True,exist_ok=True);m.dump(a.out/"inference.json",result)
    print("N2_INFERENCE "+json.dumps(result,allow_nan=False),flush=True)
if __name__=="__main__":main()
