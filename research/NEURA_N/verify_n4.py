"""Independent count probability and semantic scoring; deterministic fit checks."""
import argparse,gzip,json,math,random,itertools
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import n4_observer as m
def counter_fit(x,k):
    c=Counter()
    for w in x:
        for j,s in enumerate(w):c[j,tuple(w[max(0,j-k):j]),s]+=1
    return c
def bits(w,k,c):
    out=0.
    for j,s in enumerate(w):
        p=tuple(w[max(0,j-k):j]);n=sum(c[j,p,i] for i in range(8));out-=math.log2((c[j,p,s]+.5)/(n+4))
    return out
def oracle_nb(x,labels,q):
    # Separate direct categorical count calculation, no vector einsum.
    W=len(q);n=len(labels)
    kinds=[0,1];groups=[[i for i,(k,v) in enumerate(labels) if k==a] for a in kinds]
    def logtype(a):
        inds=groups[a];return math.log((len(inds)+.5)/(n+1))+sum(math.log((sum(x[i][j]==s for i in inds)+.5)/(len(inds)+4)) for j,s in enumerate(q))
    k=max(kinds,key=logtype);inds=groups[k];K=3-k;v=[]
    for j in range(108):
        def logval(c):
            ii=[i for i in inds if labels[i][1][j]==c]
            return math.log((len(ii)+.5)/(len(inds)+K*.5))+sum(math.log((sum(x[i][p]==s for i in ii)+.5)/(len(ii)+4)) for p,s in enumerate(q))
        v.append(max(range(K),key=logval))
    return k,v
def score(t,y,truth):
    k,v=truth
    if t!=k:return 0,0.,0
    return int(y==v),sum(a==b for a,b in zip(y,v))/108,1
def verify(seed,arm,rows,data,n2,n3,out):
    stem=f"{seed}_{arm}";case=json.loads((out/(stem+"_case.json")).read_text());p=out/(stem+"_predictions.json.gz")
    assert m.sha(p)==case["raw_sha256"] and case["no_test_fit"] and case["train_count"]==380
    with gzip.open(p,"rt") as f:raw=json.load(f)
    ev,ev3,ins,er=m.load_case(seed,arm,n2,n3);rr,groups,tests,q,ix=m.plan(rows,data,ev,ev3,ins,er,arm)
    qs=raw["queries"];assert qs==q.tolist() and raw["mapping"]==ix.tolist()
    tr=groups["train"];train=[qs[ix[i]] for i in tr];labels=[(0 if z["type"]=="I" else 1,list(bytes.fromhex(z["denotation"]))) for z in rr];tl=[labels[i] for i in tr]
    counts=0;grammar_checks=0;oracle_checks=0
    if arm!="no_channel":
        g=case["grammar_fit"];idx=list(range(380));random.Random(seed*100+41).shuffle(idx);n=304
        assert g["selection_train_indices"]==idx[:n] and g["selection_validation_indices"]==idx[n:]
        sh=[w.copy() for w in train];rng=random.Random(seed*100+42)
        for j in range(8):
            ids=list(range(380));rng.shuffle(ids)
            for i,z in enumerate(ids):sh[i][j]=train[z][j]
            assert Counter(w[j] for w in sh)==Counter(w[j] for w in train)
        def select(x):
            z=[x[i] for i in idx[:n]];v=[x[i] for i in idx[n:]]
            vals=[sum(bits(w,k,counter_fit(z,k)) for w in v)/len(v) for k in (1,2)]
            return (1 if vals[0]<=vals[1] else 2),vals
        # Fit each validation model only once to keep qualification bounded.
        def select_fast(x):
            z=[x[i] for i in idx[:n]];v=[x[i] for i in idx[n:]];cs=[counter_fit(z,k) for k in (1,2)]
            vals=[sum(bits(w,k,c) for w in v)/len(v) for k,c in zip((1,2),cs)]
            return (1 if vals[0]<=vals[1] else 2),vals
        k,sel=select_fast(train);sk,ssel=select_fast(sh)
        assert k==g["selected_order"] and sk==g["shuffled_selected_order"] and np.allclose(sel,g["selection_bits"],rtol=0,atol=1e-10) and np.allclose(ssel,g["shuffled_selection_bits"],rtol=0,atol=1e-10)
        spec={"position":(0,train),"markov1":(1,train),"markov2":(2,train),"selected_markov":(k,train),"shuffled_selected_markov":(sk,sh)}
        for name,(order,x) in spec.items():
            c=counter_fit(x,order);model_cost=3+(name in ("selected_markov","shuffled_selected_markov"))
            for j in range(8):
                for ctx in itertools.product(range(8),repeat=min(j,order)):
                    total=sum(c[j,ctx,i] for i in range(8));p=[(c[j,ctx,i]+.5)/(total+4) for i in range(8)];assert abs(sum(p)-1)<1e-12
                    model_cost+=2*(total+1).bit_length()-1+(math.comb(total+7,7)-1).bit_length()
            assert model_cost==g["cost_bits"][name]
            assert np.allclose([bits(w,order,c) for w in qs],raw["grammar_bits"][name],rtol=0,atol=1e-10);grammar_checks+=len(qs)
        freq=Counter(map(tuple,train));assert (sum(freq.values())+8**8*8**-8)/(381)==1
        assert np.allclose([-math.log2((freq[tuple(w)]+8**-8)/381) for w in qs],raw["grammar_bits"]["whole_message_memory"],rtol=0,atol=1e-10)
        assert raw["grammar_bits"]["uniform"]==[24.]*len(qs)
        assert g["cost_bits"]["whole_message_memory"]==3+2*(381).bit_length()-1+380*24
        assert g["cost_bits"]["uniform"]==3
        grammar_checks+=2*len(qs)
    else:assert case["grammar_fit"] is None and raw["grammar_bits"]=={}
    predictions={}
    for b in m.SEM:
        d=raw["semantic"][b];y=[list(bytes.fromhex(v)) for v in d["denotation"]];t=d["type"]
        assert len(t)==len(y)==len(qs) and all(k in (0,1) and len(v)==108 and all(0<=a<3-k for a in v) for k,v in zip(t,y));predictions[b]=(t,y)
    # Independent semantic-fit spot oracle on fixed first/last and deterministic interior queries.
    # Near floating ties may change argmax; use same strict deterministic rule, compare values.
    shuffled=list(range(380));random.Random(seed*100+43).shuffle(shuffled);sl=[tl[i] for i in shuffled]
    chosen=sorted({0,len(qs)//2,len(qs)-1})
    for j in chosen:
        q=qs[j]
        for b,xx,ll,qq in (("position_naive_bayes",train,tl,q),("shuffled_target_naive_bayes",train,sl,q),("no_channel_prior",[[]]*380,tl,[])):
            # Full reference probabilities; tie handling is checked below with tolerance only for equal scores.
            t,y=oracle_nb(xx,ll,qq);tt,yy=predictions[b]
            # Exact equality expected except machine-roundoff ties; semantic score replay always exact.
            if (t,y)!=(tt[j],yy[j]):
                # Recompute selected and reference scores in a deterministic sum; accept only numerical ties.
                def check_tie():
                    from math import fsum
                    def val(a,c=None,pos=None):
                        ii=[i for i,(k,v) in enumerate(ll) if k==a]
                        n=len(ii);idx2=ii if c is None else [i for i in ii if ll[i][1][pos]==c]
                        prior=math.log((len(idx2)+.5)/((380+1) if c is None else n+(3-a)*.5))
                        return fsum([prior]+[math.log((sum(xx[i][p]==s for i in idx2)+.5)/(len(idx2)+4)) for p,s in enumerate(qq)])
                    assert abs(val(tt[j])-max(val(0),val(1)))<1e-10
                    a=tt[j]
                    for pos,c in enumerate(yy[j]):assert abs(val(a,c,pos)-max(val(a,d,pos) for d in range(3-a)))<1e-10
                check_tie()
            oracle_checks+=1
        mem=min(range(380),key=lambda i:sum(a!=b for a,b in zip(train[i],q)));assert (predictions["nearest_hamming_memory"][0][j],predictions["nearest_hamming_memory"][1][j])==tl[mem];oracle_checks+=1
    def check_scores(result,positions,targets):
        nonlocal counts
        for b,(t,y) in predictions.items():
            a=np.asarray([score(t[ix[i]],y[ix[i]],labels[j]) for i,j in zip(positions,targets)])
            d=result[b];assert d["n"]==len(a) and d["exact_count"]==int(a[:,0].sum()) and np.allclose(a.mean(0),[d[k] for k in ("typed_exact","semantic_agreement","type_accuracy")],rtol=0,atol=1e-12);counts+=len(a)
    for g,inds in groups.items():
        check_scores(case["metrics"][g]["semantic"],inds,inds)
        for b,v in raw["grammar_bits"].items():
            val=float(np.mean([v[ix[i]] for i in inds]));d=case["metrics"][g]["grammar"][b]
            assert abs(val-d["bits_per_message"])<1e-10 and abs(val+case["grammar_fit"]["cost_bits"][b]/len(inds)-d["self_contained_bits_per_message"])<1e-10
    for g,rs in tests.items():
        pos,i,d=zip(*rs)
        check_scores({b:v["target"] for b,v in case["interventions"][g].items()},pos,i)
        check_scores({b:v["donor"] for b,v in case["interventions"][g].items()},pos,d)
    return {"seed":seed,"arm":arm,"result":"PASS","grammar_probability_checks":grammar_checks,"semantic_score_checks":counts,"semantic_fit_spot_checks":oracle_checks,"train_rows":380,"query_events":len(ix)}
def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);p.add_argument("--n0",type=Path,required=True);p.add_argument("--n2",type=Path,required=True);p.add_argument("--n3",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    rows=m.n0_load(a.n0);data=m.n3_load(a.n3/"dataset.json")
    result=[verify(a.seed,b,rows,data,a.n2,a.n3,a.out) for b in m.CFG["arms"]]
    m.dump(a.out/"verification.json",result);print("N4_VERIFY "+json.dumps(result),flush=True)
if __name__=="__main__":main()
