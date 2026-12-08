"""Reproduce the published miniature-language fixture, not agent training."""
import collections, itertools, json, math, pathlib, sys
import torch
from egg.zoo.compo_vs_generalization import intervention as upstream
from scipy.stats import spearmanr

def H(xs):
    n=len(xs)
    return -sum(c/n*math.log2(c/n) for c in collections.Counter(xs).values())
def mi(x,y):
    return H(x)+H(y)-H(list(zip(x,y)))
def gap(x,z):
    scores=[]
    for col in zip(*z):
        h=H(col)
        if h>0:
            a,b=sorted(mi(a,col) for a in zip(*x))
            scores.append((b-a)/h)
    return sum(scores)/len(scores)
def lev(x,y):
    d=list(range(len(y)+1))
    for i,a in enumerate(x,1):
        e=[i]
        for j,b in enumerate(y,1):
            e.append(min(e[-1]+1,d[j]+1,d[j-1]+(a!=b)))
        d=e
    return d[-1]
def rank(xs):
    order=sorted(range(len(xs)),key=lambda i:xs[i]); r=[0.]*len(xs); i=0
    while i<len(xs):
        j=i+1
        while j<len(xs) and xs[order[i]]==xs[order[j]]:j+=1
        for k in range(i,j):r[order[k]]=(i+j-1)/2+1
        i=j
    return r
def corr(x,y):
    a=rank(x);b=rank(y);ma=sum(a)/len(a);mb=sum(b)/len(b)
    return sum((u-ma)*(v-mb) for u,v in zip(a,b))/math.sqrt(sum((u-ma)**2 for u in a)*sum((v-mb)**2 for v in b))
def main():
    conf=json.loads(pathlib.Path(sys.argv[1]).read_text())
    out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
    inputs=list(itertools.product(range(4),repeat=2))
    lang1=[(2*(a//2),a%2,b) for a,b in inputs]
    last=[(3,1,0),(3,1,1),(3,2,1),(3,3,1)]
    lang2=[(a,(0,2,3)[a],b) if a<3 else last[b] for a,b in inputs]
    lang3=[(0,0,b+4) if a==0 else (a,b+4,a) if a<3 or b==0 else (3,3,b+4) for a,b in inputs]
    onehot=torch.tensor([[int(a==i) for i in range(4)]+[int(b==i) for i in range(4)] for a,b in inputs],dtype=torch.float32)
    rows=[]
    for i,lang in enumerate([lang1,lang2,lang3]):
        assert len(set(lang))==16
        shifted=[[v+1 for v in row] for row in lang]
        t=torch.tensor(shifted); meanings=torch.tensor(inputs)
        got=[float(spearmanr(upstream.edit_dist(shifted),upstream.cosine_dist(onehot.numpy())).correlation),
             float(upstream.information_gap_representation(meanings,t)),
             float(upstream.information_gap_representation(meanings,upstream.histogram(t,9)[:,1:]))]
        pairs=list(itertools.combinations(range(16),2))
        ref=[corr([sum(a!=b for a,b in zip(inputs[j],inputs[k])) for j,k in pairs],[lev(lang[j],lang[k]) for j,k in pairs]),
             gap(inputs,lang),gap(inputs,[[row.count(v) for v in range(8)] for row in lang])]
        exp=conf["primary"]["expected"][i]
        rows.append({"language":i+1,"inputs":inputs,"messages":lang,"published":exp,"upstream":got,"independent":ref,"published_match":all(abs(a-b)<=conf["primary"]["absolute_tolerance"] for a,b in zip(got,exp)),"reference_match":all(abs(a-b)<=conf["primary"]["upstream_vs_reference_tolerance"] for a,b in zip(got,ref))})
    report={"scope":"published handcrafted metric fixture only","upstream_module":upstream.__file__,"torch":torch.__version__,"rows":rows,"result":"PASS" if all(r["published_match"] and r["reference_match"] for r in rows) else "MISMATCH"}
    (out/"benchmark.json").write_text(json.dumps(report,indent=2)+"\n")
    print("M5_BENCHMARK "+json.dumps(report,separators=(",",":")),flush=True)
    if report["result"]!="PASS":sys.exit(2)
if __name__=="__main__":main()
