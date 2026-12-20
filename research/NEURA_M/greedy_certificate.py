"""Exact finite proof certificate for entropy-greedy positional translation."""
from collections import Counter
import itertools,json,math,pathlib,sys

X=list(itertools.product(range(4),repeat=3))
P=list(itertools.permutations(range(3)))
S=list(itertools.permutations(range(4)))

def formula(rows):
    partitions=[];factor=1
    for column in zip(*rows):
        seen={};part=tuple(seen.setdefault(x,len(seen)) for x in column)
        partitions.append(part);factor*=math.factorial(4-len(seen))
    return factor*math.prod(math.factorial(m) for m in Counter(partitions).values())

def act(g,x):
    p,ms=g
    return tuple(ms[j][x[p[j]]] for j in range(3))

def fixed(gs,x):
    return [g for g in gs if act(g,x)==x]

def main():
    a=(0,0,0);G=[(p,ms) for p in P for ms in itertools.product(S,repeat=3)]
    A=fixed(G,a);assert len(A)==formula([a])==1296
    pair_hist=Counter()
    for b in X:
        if b!=a:
            q=len(fixed(A,b));assert q==formula([a,b]);pair_hist[q]+=1
    assert pair_hist=={48:54,144:9}
    table=[];checks=63
    for b in ((0,1,1),(1,1,1)):
        B=fixed(A,b);assert len(B)==48
        candidates={}
        for c in X:
            if c in (a,b):continue
            C=fixed(B,c);assert len(C)==formula([a,b,c]);checks+=1;candidates[c]=C
        minimum=min(map(len,candidates.values()));assert minimum==4
        best=[c for c,C in candidates.items() if len(C)==minimum]
        assert len(best)==36
        hist=Counter()
        for c in best:
            valid=0
            for d in X:
                if d in (a,b,c):continue
                q=len(fixed(candidates[c],d));assert q==formula([a,b,c,d]);checks+=1
                valid+=q==1
            hist[valid]+=1
        assert min(hist)==16
        table.append({'normalized_pair':[a,b],'best_third_stabilizer':minimum,'best_third_count':len(best),'identifying_fourth_histogram':dict(hist)})
    # Lexicographic adversarial pool: remove all 16 unique extensions of first three.
    anchors=[(0,0,0),(0,1,1),(1,0,2)]
    removed=[x for x in X if x not in anchors and formula(anchors+[x])==1];assert len(removed)==16
    pool=[x for x in X if x not in removed];chosen=[];sizes=[]
    for i in range(4):
        x=min((x for x in pool if x not in chosen),key=lambda x:(formula(chosen+[x]),x))
        chosen.append(x);sizes.append(formula(chosen))
    assert chosen[:3]==anchors and sizes==[1296,48,4,2]
    witnesses=[g for g in G if all(act(g,x)==x for x in chosen)]
    assert len(witnesses)==2
    report={'result':'PASS','claim':'Every pool of >=49 distinct source messages allows uniform-posterior greedy entropy selection to identify the restricted translation in <=4 paired observations, regardless of ties. 48 is insufficient for this universal guarantee.','group_size':len(G),'pair_histogram':dict(pair_hist),'representative_tables':table,'formula_vs_direct_checks':checks,'pool48_counterexample':{'excluded':removed,'greedy_anchors':chosen,'stabilizer_sizes':sizes,'two_consistent_group_elements':witnesses},'scope':'restricted positional bijections; exact uniform posterior; paired observations; not arbitrary languages','proof_status':'finite certificate executed; no formal proof assistant; novelty unchecked'}
    out=pathlib.Path(sys.argv[1]);(out/'greedy_certificate.json').write_text(json.dumps(report,indent=2)+'\n')
    print('M1_GREEDY_CERTIFICATE '+json.dumps(report,separators=(',',':')),flush=True)
if __name__=='__main__':main()
