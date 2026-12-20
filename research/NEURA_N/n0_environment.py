"""N0: typed finite expression environment. No agent or message semantics."""
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).parent
SIGNATURES = {
    "add": ("I","II"), "sub": ("I","II"), "mul": ("I","II"),
    "neg": ("I","I"), "if": ("I","BII"),
    "eq": ("B","II"), "lt": ("B","II"), "not": ("B","B"),
    "and": ("B","BB"), "or": ("B","BB"),
}
LEAVES = {"I": ("x","y","z","0","1","2"), "B": ("p","q","F","T")}
COMMUTATIVE = {"add","mul","eq","and","or"}
VARS = ("x","y","z","p","q")
ASSIGNMENTS = tuple(itertools.product(range(3),range(3),range(3),range(2),range(2)))
OPS = {t: tuple(o for o,(out,_) in SIGNATURES.items() if out==t) for t in LEAVES}

def encode(tree):
    return json.dumps(tree,separators=(",",":"),ensure_ascii=True)

def canonical(tree):
    if isinstance(tree,str):
        if not any(tree in vals for vals in LEAVES.values()):
            raise ValueError("unknown terminal")
        return tree
    if not isinstance(tree,(tuple,list)) or not tree or tree[0] not in SIGNATURES:
        raise ValueError("unknown operator")
    op,*args=tree
    out,ins=SIGNATURES[op]
    if len(args)!=len(ins):
        raise ValueError("arity")
    cs=[canonical(x) for x in args]
    if tuple(kind(x) for x in cs)!=tuple(ins):
        raise ValueError("type")
    if op in COMMUTATIVE:
        cs.sort(key=encode)
    return (op,*cs)

def kind(t):
    if isinstance(t,str):
        for k,vals in LEAVES.items():
            if t in vals:
                return k
        raise ValueError("terminal")
    return SIGNATURES[t[0]][0]

def depth(t):
    return 0 if isinstance(t,str) else 1+max(map(depth,t[1:]))

def nodes(t):
    return 1 if isinstance(t,str) else 1+sum(map(nodes,t[1:]))

def flags(t):
    if isinstance(t,str):
        return False,False
    op,*xs=t
    children=[x[0] for x in xs if not isinstance(x,str)]
    other=[flags(x) for x in xs]
    comp=(op in ("sub","if") and "mul" in children) or (op in ("eq","lt") and any(z in children for z in ("add","mul")))
    return comp or any(c for c,_ in other), len(children)>=2 or any(s for _,s in other)

def evaluate(t,env):
    if isinstance(t,str):
        if t in env:
            return env[t]
        return {"0":0,"1":1,"2":2,"F":0,"T":1}[t]
    op,*args=t
    a=[evaluate(x,env) for x in args]
    if op=="add": return (a[0]+a[1])%3
    if op=="sub": return (a[0]-a[1])%3
    if op=="mul": return (a[0]*a[1])%3
    if op=="neg": return -a[0]%3
    if op=="if": return a[1] if a[0] else a[2]
    if op=="eq": return int(a[0]==a[1])
    if op=="lt": return int(a[0]<a[1])
    if op=="not": return 1-a[0]
    if op=="and": return a[0]&a[1]
    if op=="or": return a[0]|a[1]
    raise ValueError(op)

def denotation(t):
    return bytes(evaluate(t,dict(zip(VARS,v))) for v in ASSIGNMENTS)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def observation(t):
    # Prefix operators have fixed arity. No identity, split, or denotation metadata.
    if isinstance(t,str): return [t]
    return [t[0]]+[s for x in t[1:] for s in observation(x)]

def generate(rng,t,d):
    if d==0: return rng.choice(LEAVES[t])
    op=rng.choice(OPS[t])
    ins=SIGNATURES[op][1]
    deep=rng.randrange(len(ins))
    return canonical((op,*[generate(rng,k,d-1 if i==deep else rng.randrange(d)) for i,k in enumerate(ins)]))

def accepted(split,c,s):
    if split in ("train","dev"): return not c and not s
    if split=="composition": return c and not s
    if split=="shape": return s and not c
    return True

def record(t,split):
    k=kind(t)
    val=denotation(t)
    c,s=flags(t)
    return {"split":split,"tree":t,"type":k,"depth":depth(t),"nodes":nodes(t),
            "composition":c,"shape":s,"canonical_sha256":sha(encode(t).encode()),
            "semantic_sha256":sha(k.encode()+val),"denotation":val.hex(),
            "observation":observation(t)}

def build(cfg):
    rng=random.Random(cfg["seed"])
    records=[]
    seen_tree=set()
    seen_sem=set()
    audit=[]
    for split,d,count in cfg["strata"]:
        for k in ("I","B"):
            rejected=Counter()
            have=0
            attempts=0
            while have<count//2 and attempts<cfg["max_attempts_per_stratum"]:
                attempts+=1
                t=generate(rng,k,d)
                if nodes(t)>cfg["max_nodes"]:
                    rejected["size"]+=1; continue
                c,s=flags(t)
                if not accepted(split,c,s):
                    rejected["holdout_rule"]+=1; continue
                key=encode(t)
                if key in seen_tree:
                    rejected["canonical_duplicate"]+=1; continue
                val=denotation(t)
                if (k,val) in seen_sem:
                    rejected["semantic_duplicate"]+=1; continue
                seen_tree.add(key);seen_sem.add((k,val))
                records.append(record(t,split));have+=1
            if have!=count//2:
                raise RuntimeError(f"quota exhausted: {split=} {d=} {k=} {have=} {rejected=}")
            audit.append({"split":split,"depth":d,"type":k,"accepted":have,"attempts":attempts,"rejected":dict(rejected)})
    aliases=[]
    for k in ("I","B"):
        candidates=[r for r in records if r["split"]=="train" and r["type"]==k and r["depth"]<=2]
        for r in candidates[:20]:
            t=canonical(("add",r["tree"],"0") if k=="I" else ("not",("not",r["tree"])))
            alias=record(t,"alias_diagnostic")
            assert alias["semantic_sha256"]==r["semantic_sha256"]
            assert alias["canonical_sha256"]!=r["canonical_sha256"]
            assert encode(t) not in seen_tree
            alias["source_canonical_sha256"]=r["canonical_sha256"]
            aliases.append(alias)
    return {"schema":1,"records":records,"aliases":aliases,"generation_audit":audit,
            "assignment_order":list(ASSIGNMENTS),"variable_order":list(VARS)}

def main():
    cfg=json.loads((ROOT/"n0_protocol.json").read_text())
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    data=build(cfg)
    # JSON serialization forms the immutable dataset and not an agent input.
    payload=(json.dumps(data,sort_keys=True,separators=(",",":"))+"\n").encode()
    assert payload==(json.dumps(build(cfg),sort_keys=True,separators=(",",":"))+"\n").encode()
    (out/"dataset.json").write_bytes(payload)
    counts=Counter(r["split"] for r in data["records"])
    summary={"dataset_sha256":sha(payload),"records":len(data["records"]),
             "aliases":len(data["aliases"]),"counts":dict(counts),
             "attempts":sum(x["attempts"] for x in data["generation_audit"]),
             "rejected":dict(sum((Counter(x["rejected"]) for x in data["generation_audit"]),Counter())),
             "deterministic_regeneration":True}
    (out/"generation_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("N0_GENERATE "+json.dumps(summary,sort_keys=True),flush=True)

if __name__=="__main__":
    main()
