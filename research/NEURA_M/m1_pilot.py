"""M1 prospective paired grounding pilot. Standard library only, no historical retraining."""
from __future__ import annotations
import ast, collections, gzip, hashlib, io, itertools, json, math, os, pathlib, platform, random, struct, subprocess, sys, time, zipfile

HERE = pathlib.Path(__file__).resolve().parent
STATES = tuple(itertools.product(range(4), repeat=3))
PERMS = tuple(itertools.permutations(range(3)))
CODES = range(64)

def pack(v):
    return 16*int(v[0])+4*int(v[1])+int(v[2])

def hamming(a,b):
    return sum(x!=y for x,y in zip(STATES[a],STATES[b]))

def sha(b):
    return hashlib.sha256(b).hexdigest()

def read_npy(raw):
    # Minimal read-only parser: archived C-order integer/float arrays only.
    if raw[:6]!=b'\x93NUMPY':
        raise ValueError("NPY magic")
    major=raw[6]
    if major==1:
        n=struct.unpack_from('<H',raw,8)[0]; start=10
    elif major in (2,3):
        n=struct.unpack_from('<I',raw,8)[0]; start=12
    else:
        raise ValueError("unsupported NPY version")
    header=ast.literal_eval(raw[start:start+n].decode('latin1' if major<3 else 'utf8'))
    if header['fortran_order']:
        raise ValueError("Fortran layout unsupported")
    shape=tuple(header['shape']); count=math.prod(shape)
    fmt={'<i8':'q','<i4':'i','<i2':'h','|i1':'b','|u1':'B','<u8':'Q','<u4':'I','<f4':'f','<f8':'d','|b1':'?'}.get(header['descr'])
    if fmt is None:
        raise ValueError("unsupported dtype "+header['descr'])
    data=struct.unpack('<'+str(count)+fmt,raw[start+n:])
    return shape,data

def load_npz(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        return {p[:-4]:read_npy(z.read(p)) for p in z.namelist() if p.endswith('.npy')}

def historical_codes(archive):
    raw=archive.read_bytes()
    if sha(raw)!='0fff0987c05933a3368f9e74f2bd40f0cc8ddea3286cde02a2abe7b732122017':
        raise ValueError("unverified historical bytes")
    for v in ('1.2','1.1'):
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            raw=z.read('history/NEURA_Research_Package_v'+v+'.zip')
    perfect=[]; unselected=[]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for path in sorted(z.namelist()):
            if not path.startswith('NEURA_J/results/') or not path.endswith('.json') or not ('factor_shaped' in path or 'factor_exact' in path):
                continue
            stem=pathlib.Path(path).stem
            rows=[r for r in json.loads(z.read(path)) if r['step']==900]
            evals=load_npz(z.read('NEURA_J/logs/'+stem+'_900_eval.npz'))
            ms,mm=evals['message']; ps,pp=evals['prediction']
            if ms!=(len(rows),64,3) or ps!=ms:
                raise ValueError("historical shape mismatch")
            if tuple(evals['state'][1])!=tuple(itertools.chain.from_iterable(STATES)):
                raise ValueError("historical state order")
            selected=[i for i,r in enumerate(rows) if r['perfect'] or (stem=='modular_factor_shaped' and 201<=r['seed']<=210)]
            if not selected:
                continue
            weights=load_npz(z.read('NEURA_J/models/'+stem+'_900.npz'))
            for i in selected:
                row=rows[i]
                msg=[pack(mm[i*192+k:i*192+k+3]) for k in range(0,192,3)]
                original=[pack(pp[i*192+k:i*192+k+3]) for k in range(0,192,3)]
                b0=weights['b0'][1][i*768:(i+1)*768]
                b1=weights['b1'][1][i*64:(i+1)*64]
                b2=weights['b2'][1][i*768:(i+1)*768]
                b3=weights['b3'][1][i*12:(i+1)*12]
                decoder=[]
                for x in STATES:
                    inputs=[4*j+x[j] for j in range(3)]
                    hidden=[math.tanh(b1[k]+sum(b0[q*64+k] for q in inputs)) for k in range(64)]
                    logits=[b3[j]+sum(hidden[k]*b2[k*12+j] for k in range(64)) for j in range(12)]
                    decoder.append(pack([max(range(4),key=lambda q:logits[4*j+q]) for j in range(3)]))
                if [decoder[m] for m in msg]!=original:
                    raise ValueError("historical receiver replay discrepancy: "+stem+" "+str(row['seed']))
                rec={'id':stem+':'+str(row['seed']), 'messages':msg,'decoder':decoder}
                if row['perfect']:
                    if len(set(msg))!=64 or original!=list(CODES):
                        raise ValueError("perfect historical code invalid")
                    perfect.append(rec)
                if stem=='modular_factor_shaped' and 201<=row['seed']<=210:
                    unselected.append(rec)
    if len(perfect)!=7 or len(unselected)!=10:
        raise ValueError(f"historical population mismatch {len(perfect)} {len(unselected)}")
    return perfect,sorted(unselected,key=lambda r:int(r['id'].split(':')[-1]))

def learned(seed,episodes,epsilon,out):
    # Independently initialized policies and RNGs. Scalar success updates only.
    a=random.Random(seed+1); b=random.Random(seed+2); env=random.Random(seed+3)
    send=[a.randrange(64) for _ in CODES]; receive=[b.randrange(64) for _ in CODES]
    events=bytearray(); success=0
    for _ in range(episodes):
        x=env.randrange(64)
        m=a.randrange(64) if a.random()<epsilon else send[x]
        y=b.randrange(64) if b.random()<epsilon else receive[m]
        r=int(x==y)
        # Each local update depends only on its own observation/action and scalar reward.
        if r:
            send[x]=m
            receive[m]=y
        events.extend((x,m,y,r)); success+=r
    p=out/(str(seed)+'.bin.gz')
    p.write_bytes(gzip.compress(bytes(events),mtime=0))
    return {'id':'bandit:'+str(seed),'messages':send,'decoder':receive,'training':{'episodes':episodes,'success':success,'seed':seed,'raw_event_sha256':sha(events),'compressed_sha256':sha(p.read_bytes()),'path':p.name}}

def engineered(seed,kind):
    r=random.Random(seed)
    if kind=='nonpositional':
        msg=list(CODES);r.shuffle(msg)
    elif kind=='nonbijective':
        perm=list(range(3));r.shuffle(perm)
        maps=[r.sample(range(4),4) for _ in range(3)]
        maps[0][1]=maps[0][0]; maps[0][3]=maps[0][2]
        msg=[pack([maps[j][s[k]] for j,k in enumerate(perm)]) for s in STATES]
    else:
        raise ValueError(kind)
    decoder=[0]*64
    for x in reversed(list(CODES)):
        decoder[msg[x]]=x
    return {'id':kind+':'+str(seed),'messages':msg,'decoder':decoder}

def posterior(pairs,bijective):
    """Only paired observations, never a full target code table, enter fitting."""
    out=[]
    for p in PERMS:
        maps=[{} for _ in range(3)]
        valid=True
        for a,b in pairs:
            s,t=STATES[a],STATES[b]
            for j,k in enumerate(p):
                old=maps[j].get(s[k])
                if old is not None and old!=t[j]:
                    valid=False
                elif bijective and old is None and t[j] in maps[j].values():
                    valid=False
                maps[j][s[k]]=t[j]
        if valid:
            weight=math.prod(math.factorial(4-len(m)) if bijective else 4**(4-len(m)) for m in maps)
            out.append((p,maps,weight))
    return out

def predictive(x,post,bijective):
    counts=[0]*64
    for p,maps,w in post:
        options=[]
        for j,k in enumerate(p):
            m=maps[j]; value=STATES[x][k]
            options.append([m[value]] if value in m else [v for v in range(4) if not bijective or v not in m.values()])
        # All completions are equally likely, hence integer mass per output.
        each=w//math.prod(map(len,options))
        for t in itertools.product(*options):
            counts[pack(t)]+=each
    return counts

def entropy(c):
    total=sum(c)
    return math.log2(total)-sum(v*math.log2(v) for v in c if v)/total if total else 0.

def vote(values):
    c=collections.Counter(values)
    return min(c,key=lambda v:(-c[v],v)) if c else 0

def nearest(x,pairs):
    if not pairs:
        return 0
    dist=min(hamming(x,a) for a,_ in pairs)
    return vote(b for a,b in pairs if hamming(x,a)==dist)

def choose(selector,remaining,src,pairs,post,bijective,rng):
    if selector=='random':
        return rng.choice(remaining)
    if selector=='diversity' or not post:
        return max(remaining,key=lambda i:(min((hamming(src[i],a) for a,_ in pairs),default=0),-i))
    scores={i:entropy(predictive(src[i],post,bijective)) for i in remaining}
    mx=max(scores.values())
    return min(i for i,v in scores.items() if mx-v<=1e-12)

def evaluate(pred,test,dst,decode):
    return {'exact_message':sum(v==dst[x] for x,v in zip(test,pred))/len(test),
            'exact_task':sum(decode[v]==x for x,v in zip(test,pred))/len(test),
            'attribute_task':sum(3-hamming(decode[v],x) for x,v in zip(test,pred))/(3*len(test))}

def simulate(src,dst,decode,pool,test,selector,seed,bijective,budgets):
    if set(pool)&set(test) or sorted(pool+test)!=list(CODES):
        raise ValueError("split overlap or coverage")
    rng=random.Random(seed); pairs=[]; order=[]; records=[]
    for n in range(1,max(budgets)+1):
        post=posterior(pairs,bijective)
        i=choose(selector,[x for x in pool if x not in order],src,pairs,post,bijective,rng)
        order.append(i); pairs.append((src[i],dst[i]))
        if n not in budgets:
            continue
        post=posterior(pairs,bijective)
        near=[nearest(src[x],pairs) for x in test]
        pred=[]
        for x,v in zip(test,near):
            c=predictive(src[x],post,bijective)
            pred.append(max(CODES,key=lambda k:c[k]) if post else v)
        const=[vote(b for a,b in pairs)]*len(test)
        guesses={'posterior_map':pred,'nearest_neighbor':near,'constant':const,'no_pair':[0]*len(test)}
        records.append({'anchors':n,'grounding_bits':18*n,'candidate_count':sum(w for p,m,w in post),'predictions':guesses,'metrics':{k:evaluate(v,test,dst,decode) for k,v in guesses.items()}})
    return {'order':order,'records':records}

def main():
    config=json.loads(pathlib.Path(sys.argv[1]).read_text())
    archive=pathlib.Path(sys.argv[2]); out=pathlib.Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic(); perfect,other=historical_codes(archive)
    seeds=config['seeds']; cases=[]
    ordered_pairs=list(itertools.permutations(range(len(perfect)),2))
    random.Random(5100).shuffle(ordered_pairs)
    for j,seed in enumerate(seeds):
        split=config['splits'][str(seed)];pool=split['pool'];test=split['test']
        pair=[perfect[k] for k in ordered_pairs[j]]
        learned_pair=[learned(seed+off,config['training']['episodes'],config['training']['exploration'],out) for off in (100000,200000)]
        families={'historical_selected_perfect':pair,'historical_unselected':other[2*j:2*j+2],
                  'fresh_reward_only':learned_pair,
                  'synthetic_nonbijective':[engineered(seed+off,'nonbijective') for off in (400000,500000)],
                  'synthetic_nonpositional':[engineered(seed+off,'nonpositional') for off in (600000,700000)]}
        for family,(source,target) in families.items():
            src=source['messages'];dst=target['messages'];dec=target['decoder']
            bijective=family=='historical_selected_perfect'
            methods={s:simulate(src,dst,dec,pool,test,s,seed+800000,bijective,config['anchor_budgets']) for s in config['selectors']}
            # Mutate withheld labels only; fitted predictions and query choices must be invariant.
            altered=dst.copy()
            for x in test:
                altered[x]=(altered[x]+1)%64
            for s,m in methods.items():
                changed=simulate(src,altered,dec,pool,test,s,seed+800000,bijective,config['anchor_budgets'])
                if changed['order']!=m['order'] or [r['predictions'] for r in changed['records']]!=[r['predictions'] for r in m['records']]:
                    raise ValueError("held-out label leakage")
            case={'seed':seed,'family':family,'source':source,'target':target,'pool':pool,'test':test,'methods':methods,'test_label_mutation':'PASS'}
            cases.append(case)
            print('M1_CASE '+json.dumps(case,separators=(',',':')),flush=True)
    (out/'cases.json').write_text(json.dumps(cases,separators=(',',':'))+'\n')
    summary={}
    for family in config['families']:
        subset=[c for c in cases if c['family']==family]
        summary[family]={}
        for n in config['anchor_budgets']:
            summary[family][str(n)]={}
            for selector in config['selectors']:
                records=[next(r for r in c['methods'][selector]['records'] if r['anchors']==n) for c in subset]
                summary[family][str(n)][selector]={metric:sum(r['metrics']['posterior_map'][metric] for r in records)/len(records) for metric in ('exact_message','exact_task','attribute_task')}
    result={'gate':'M1','phase':config['phase'],'cases':len(cases),'seeds':seeds,'duration_seconds':time.monotonic()-started,
            'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'python':sys.version,'platform':platform.platform(),
            'cpu':platform.processor(),'source_sha256':sha(pathlib.Path(__file__).read_bytes()),'config_sha256':sha(pathlib.Path(sys.argv[1]).read_bytes()),
            'archive_sha256':sha(archive.read_bytes()),'cases_sha256':sha((out/'cases.json').read_bytes()),'summary':summary,
            'historical_replay':'actual frozen receiver weights, original 64 predictions matched; double precision inference checked against archived predictions',
            'limitations':['Pilot descriptive only; selected historical codes share lineages','Paired labels, not unpaired or strict isolated learning','New bandits trained on full task state universe; holdout refers to adapter only','Positional posterior misspecification falls back to nearest neighbor and diversity','No claim of language emergence or external independence']}
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print('M1_SUMMARY '+json.dumps(result,separators=(',',':')),flush=True)

if __name__=='__main__':
    main()
