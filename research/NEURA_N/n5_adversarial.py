"""N5 bounded exhaustive symbol substitutions on frozen N2 receivers."""
import argparse,gzip,itertools,json,math
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F
import n2_composition as m
import n5_qualification as q
def chosen(rows):
    return [i for s in q.HELD for i,r in list(enumerate(rows)) if r["split"]==s][:0]+[i for s in q.HELD for i in [j for j,r in enumerate(rows) if r["split"]==s][:4]]
def variants(msg):
    return [msg[:j]+[v]+msg[j+1:] for j in range(8) for v in range(8) if v!=msg[j]]
def donor(rows,events,i):
    a=events[i][1];pool=[j for j,r in enumerate(rows) if r["split"]==rows[i]["split"] and r["semantic_sha256"]!=rows[i]["semantic_sha256"]]
    return min(pool,key=lambda j:(sum(u!=v for u,v in zip(a,events[j][1])),j))
def metrics(rows,events,raw):
    c=Counter();n=0;ag=0.;worst=0.;best=0.;donor_ag=0.
    for i,wire,orig,vs,ps,j,dm,dp in raw:
        assert wire==events[i][1] and orig==events[i][2] and dm==events[j][1] and dp==events[j][2]
        s=q.score(rows[i],orig);ss=[q.score(rows[i],p) for p in ps];d=q.score(rows[i],dp);t=q.score(rows[j],dp)
        c["original_exact"]+=s[2];c["originally_wrong"]+=1-s[2];c["exact_preserved_all"]+=int(s[2] and all(x[2] for x in ss));c["exact_flip_if_originally_correct"]+=int(s[2] and any(not x[2] for x in ss));c["any_correct_edit_if_originally_wrong"]+=int(not s[2] and any(x[2] for x in ss));c["edit_exact_total"]+=sum(x[2] for x in ss);c["edits"]+=len(ss);c["nearest_donor_collision"]+=int(wire==dm);c["nearest_donor_target_exact"]+=d[2];c["nearest_donor_own_exact"]+=t[2];c["nearest_donor_distance_sum"]+=sum(a!=b for a,b in zip(wire,dm))
        ag+=s[3];worst+=min(x[3] for x in ss);best+=max(x[3] for x in ss);donor_ag+=d[3];n+=1
    return {"targets":n,**{k:int(c[k]) for k in ("original_exact","originally_wrong","exact_preserved_all","exact_flip_if_originally_correct","any_correct_edit_if_originally_wrong","edit_exact_total","edits","nearest_donor_collision","nearest_donor_target_exact","nearest_donor_own_exact","nearest_donor_distance_sum")},"mean_original_agreement":ag/n,"mean_worst_edit_agreement":worst/n,"mean_best_edit_agreement":best/n,"mean_donor_target_agreement":donor_ag/n}
def case(rows,root,out,seed,arm):
    stem=f"{seed}_{arm}";p=q.find(root,stem+"_weights.pt");digest=q.sha(p);w=torch.load(p,map_location="cpu",weights_only=True);r=m.Receiver();r.load_state_dict(w["receiver"]);r.eval()
    es=q.read(q.find(root,stem+"_eval.jsonl.gz"));raw=[]
    with torch.no_grad():
        for i in chosen(rows):
            wire=es[i][1];vs=variants(wire);assert len(vs)==56 and len(set(map(tuple,vs)))==56
            ps=m.pred_lists(r.decode(F.one_hot(torch.tensor(vs),8).float()))
            j=donor(rows,es,i);raw.append([i,wire,es[i][2],vs,ps,j,es[j][1],es[j][2]])
    assert q.sha(p)==digest
    path=out/(stem+"_edits.jsonl.gz")
    with gzip.open(path,"wt") as f:
        for x in raw:m.event(f,x)
    result={"seed":seed,"arm":arm,"weight_sha256":digest,"events_sha256":q.sha(path),"new_training_events":0,"metrics":metrics(rows,es,raw)}
    q.dump(out/(stem+"_adversarial.json"),result)
def verify(rows,root,out,seed,arm):
    stem=f"{seed}_{arm}";p=q.find(root,stem+"_weights.pt");s=json.loads((out/(stem+"_adversarial.json")).read_text());assert s["weight_sha256"]==q.sha(p) and s["new_training_events"]==0
    raw=q.read(out/(stem+"_edits.jsonl.gz"));assert s["events_sha256"]==q.sha(out/(stem+"_edits.jsonl.gz"));assert [v[0] for v in raw]==chosen(rows)
    es=q.read(q.find(root,stem+"_eval.jsonl.gz"));w=torch.load(p,map_location="cpu",weights_only=True);r=m.Receiver();r.load_state_dict(w["receiver"]);r.eval();checks=0
    with torch.no_grad():
        for i,msg,orig,vs,ps,j,dm,dp in raw:
            expected={tuple(msg[:a]+[b]+msg[a+1:]) for a,b in itertools.product(range(8),range(8)) if b!=msg[a]}
            assert set(map(tuple,vs))==expected and len(vs)==56
            assert j==donor(rows,es,i) and rows[i]["semantic_sha256"]!=rows[j]["semantic_sha256"]
            wires=torch.tensor([msg,dm]+vs);pred=m.pred_lists(r.decode(F.one_hot(wires,8).float()))
            assert pred==[orig,dp]+ps
            for a,b in zip(vs,ps):
                assert sum(x!=y for x,y in zip(msg,a))==1 and np.allclose(q.score(rows[i],b),m.score(rows[i],b),rtol=0,atol=1e-12);checks+=1
    assert s["metrics"]==metrics(rows,es,raw)
    return checks
def main():
    p=argparse.ArgumentParser();p.add_argument("--n0",type=Path,required=True);p.add_argument("--root",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    assert q.sha(a.n0)==q.CFG["sources"]["n0_sha"];data=json.loads(a.n0.read_text());rows=data["records"]+data["aliases"];assert len(chosen(rows))==16
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);cases=[];checks=0
    for seed in q.CFG["adversarial"]["seeds"]:
        for arm in q.CFG["adversarial"]["arms"]:
            case(rows,a.root,a.out,seed,arm);checks+=verify(rows,a.root,a.out,seed,arm)
            cases.append(json.loads((a.out/f"{seed}_{arm}_adversarial.json").read_text()))
    assert len(cases)==100 and checks==89600
    byarm={}
    for arm in q.CFG["adversarial"]["arms"]:
        cs=[c["metrics"] for c in cases if c["arm"]==arm]
        byarm[arm]={k:float(np.mean([c[k] for c in cs])) if k.startswith("mean_") else sum(c[k] for c in cs) for k in cs[0]}
    result={"result":"PASS","cases":len(cases),"targets":sum(c["metrics"]["targets"] for c in cases),"single_symbol_edits":checks,"reference_semantic_checks":checks,"new_training_events":0,"armstats":byarm,"scope":"Exhaustive single-symbol edit set on prospectively fixed 16 heldout rows per seed-arm; not global robustness or evidence of useful original communication."}
    q.dump(a.out/"adversarial_summary.json",result);print("N5_ADVERSARIAL "+json.dumps(result,allow_nan=False),flush=True)
if __name__=="__main__":main()
