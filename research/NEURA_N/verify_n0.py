"""Independent N0 verifier: separate prefix parser, vector semantics, split audit.
Does not import the generating implementation."""
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
import sys

# Separate type declarations and vector operations.
OPS = {"add":("I","II"),"sub":("I","II"),"mul":("I","II"),
       "neg":("I","I"),"if":("I","BII"),"eq":("B","II"),
       "lt":("B","II"),"not":("B","B"),"and":("B","BB"),"or":("B","BB")}
TERM = {x:"I" for x in ("x","y","z","0","1","2")}
TERM.update({x:"B" for x in ("p","q","F","T")})
COMM = ("add","mul","eq","and","or")
GRID = list(itertools.product(range(3),range(3),range(3),range(2),range(2)))
def digest(b): return hashlib.sha256(b).hexdigest()
def serial(x): return json.dumps(x,separators=(",",":"))
def vec(op,children):
    # Truth-table lookup, independent of production recursive evaluator.
    tables={
        "add":(0,1,2,1,2,0,2,0,1),
        "sub":(0,2,1,1,0,2,2,1,0),
        "mul":(0,0,0,0,1,2,0,2,1),
        "neg":(0,2,1),
        "eq":(1,0,0,0,1,0,0,0,1),
        "lt":(0,1,1,0,0,1,0,0,0),
        "not":(1,0),"and":(0,0,0,1),"or":(0,1,1,1),
    }
    if op=="if":
        return bytes([a,b][p==0] for p,a,b in zip(*children))
    sizes=[3 if t=="I" else 2 for t in OPS[op][1]]
    out=[]
    for args in zip(*children):
        idx=0
        for n,v in zip(sizes,args):
            assert 0<=v<n
            idx=idx*n+v
        out.append(tables[op][idx])
    return bytes(out)
def parse(tokens):
    stack=[]
    for tok in reversed(tokens):
        if tok in TERM:
            if tok in ("x","y","z","p","q"):
                v=bytes(row["xyzpq".index(tok)] for row in GRID)
            else:
                v=bytes([{"0":0,"1":1,"2":2,"F":0,"T":1}[tok]]*len(GRID))
            stack.append((tok,TERM[tok],0,1,False,False,v))
            continue
        if tok not in OPS:
            raise ValueError("unknown token")
        k,ins=OPS[tok]
        if len(stack)<len(ins): raise ValueError("arity")
        cs=[stack.pop() for _ in ins]
        if "".join(c[1] for c in cs)!=ins: raise ValueError("type")
        trees=[c[0] for c in cs]
        if tok in COMM: trees.sort(key=serial)
        direct=[x[0] for x in trees if isinstance(x,list)]
        comp=(tok in ("sub","if") and "mul" in direct) or (tok in ("eq","lt") and any(z in direct for z in ("add","mul")))
        stack.append(([tok,*trees],k,1+max(x[2] for x in cs),
                      1+sum(x[3] for x in cs),
                      comp or any(x[4] for x in cs),
                      len(direct)>1 or any(x[5] for x in cs),
                      vec(tok,[x[6] for x in cs])))
    if len(stack)!=1: raise ValueError("extra tokens")
    return stack[0]
def check_row(r):
    tree,k,d,n,c,s,v=parse(r["observation"])
    assert (tree,k,d,n,c,s)==(r["tree"],r["type"],r["depth"],r["nodes"],r["composition"],r["shape"])
    assert v.hex()==r["denotation"]
    assert digest(serial(tree).encode())==r["canonical_sha256"]
    assert digest(k.encode()+v)==r["semantic_sha256"]
    return k,v
def main():
    out=Path(sys.argv[1])
    cfg=json.loads((Path(__file__).parent/"n0_protocol.json").read_text())
    raw=(out/"dataset.json").read_bytes()
    data=json.loads(raw)
    assert data["assignment_order"]==[list(x) for x in GRID]
    assert data["variable_order"]==list("xyzpq")
    trees,sem={},set()
    counts=Counter()
    for r in data["records"]:
        key=check_row(r)
        assert r["canonical_sha256"] not in trees
        assert key not in sem
        trees[r["canonical_sha256"]]=r
        sem.add(key)
        assert r["nodes"]<=cfg["max_nodes"]
        s=r["split"]
        c,h=r["composition"],r["shape"]
        if s in ("train","dev"): assert not c and not h and 1<=r["depth"]<=3
        elif s=="composition": assert c and not h and 2<=r["depth"]<=3
        elif s=="shape": assert h and not c and 2<=r["depth"]<=3
        elif s in ("depth4","depth5"): assert r["depth"]==int(s[-1])
        else: raise ValueError(s)
        counts[s,r["depth"],r["type"]]+=1
    expected={(s,d,k):n//2 for s,d,n in cfg["strata"] for k in ("I","B")}
    assert counts==expected
    alias_ids=set()
    for a in data["aliases"]:
        key=check_row(a)
        orig=trees[a["source_canonical_sha256"]]
        assert orig["split"]=="train"
        assert a["semantic_sha256"]==orig["semantic_sha256"]
        assert a["canonical_sha256"] not in trees and a["canonical_sha256"] not in alias_ids
        assert key in sem
        alias_ids.add(a["canonical_sha256"])
    assert len(alias_ids)==40
    # Adversarial grammar and role tests.
    invalid=[[],["unknown"],["add","x"],["add","p","x"],["x","y"],["if","x","y","z"],["not","1"],["and","x","q"]]
    for seq in invalid:
        try: parse(seq)
        except ValueError: pass
        else: raise AssertionError(seq)
    pairs=[
      (["sub","x","y"],["sub","y","x"],False),
      (["lt","x","y"],["lt","y","x"],False),
      (["if","p","x","y"],["if","p","y","x"],False),
      (["add","x","y"],["add","y","x"],True),
      (["not","not","p"],["p"],True),
      (["sub","x","x"],["0"],True),
      (["not","and","p","q"],["and","not","p","q"],False),
    ]
    for a,b,equal in pairs:
        assert (parse(a)[6]==parse(b)[6])==equal
    audit=data["generation_audit"]
    assert len(audit)==len(expected)
    assert all(x["accepted"]==expected[x["split"],x["depth"],x["type"]] and
               x["accepted"]+sum(x["rejected"].values())==x["attempts"] for x in audit)
    result={"result":"PASS","dataset_sha256":digest(raw),"primary_records":len(trees),
            "semantic_identities":len(sem),"alias_diagnostics":len(alias_ids),
            "truth_table_comparisons":(len(trees)+len(alias_ids))*len(GRID),
            "strata_checked":len(expected),"invalid_prefix_rejections":len(invalid),
            "role_and_equivalence_witnesses":len(pairs),
            "scope":"separate prefix stack and lookup table implementation, same runtime; no learning"}
    (out/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print("N0_VERIFY "+json.dumps(result,sort_keys=True),flush=True)
if __name__=="__main__": main()
