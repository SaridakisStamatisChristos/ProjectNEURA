"""Independent M1 verifier. Does not import the experiment implementation."""
import collections,gzip,hashlib,itertools,json,math,pathlib,random,sys

def require(condition,message):
    if not condition:
        raise ValueError(message)

def d(a,b):
    return sum(((a>>k)&3)!=((b>>k)&3) for k in (0,2,4))

def ref_vote(values):
    values=list(values)
    return min(set(values),key=lambda x:(-values.count(x),x)) if values else 0

def check_training(model,out):
    r=model['training']; events=gzip.decompress((out/r['path']).read_bytes())
    require(hashlib.sha256(events).hexdigest()==r['raw_event_sha256'],"raw event hash")
    require(hashlib.sha256((out/r['path']).read_bytes()).hexdigest()==r['compressed_sha256'],"compressed event hash")
    require(len(events)==4*r['episodes'],"event length")
    seed=r['seed']; gen_a=random.Random(seed+1);gen_b=random.Random(seed+2);gen_world=random.Random(seed+3)
    a=[gen_a.randrange(64) for _ in range(64)]; b=[gen_b.randrange(64) for _ in range(64)]
    score=0
    for i in range(0,len(events),4):
        x,m,y,reward=events[i:i+4]
        require(x==gen_world.randrange(64),"environment RNG")
        expect_m=gen_a.randrange(64) if gen_a.random()<.25 else a[x]
        expect_y=gen_b.randrange(64) if gen_b.random()<.25 else b[m]
        require((m,y,reward)==(expect_m,expect_y,int(x==y)),"action/reward replay")
        if reward:
            a[x]=m;b[m]=y;score+=1
    require(a==model['messages'] and b==model['decoder'] and score==r['success'],"learned state replay")
    return r['episodes']

def apply(g,x):
    p,ms=g
    digits=((x>>4)&3,(x>>2)&3,x&3)
    return (ms[0][digits[p[0]]]<<4)|(ms[1][digits[p[1]]]<<2)|ms[2][digits[p[2]]]

def ent(v):
    c=collections.Counter(v);n=len(v)
    return -sum((a/n)*math.log2(a/n) for a in c.values())

def check_restricted(case):
    permutations=list(itertools.permutations(range(4)))
    universe=[(p,ms) for p in itertools.permutations(range(3)) for ms in itertools.product(permutations,repeat=3)]
    require(len(universe)==82944,"group size")
    src=case['source']['messages'];dst=case['target']['messages'];pool=case['pool'];test=case['test'];checks=0
    for name,m in case['methods'].items():
        candidates=universe
        seen=[]
        records={r['anchors']:r for r in m['records']}
        for n,i in enumerate(m['order'],1):
            if name=='information_gain':
                if n==1:
                    expected=min(pool)
                else:
                    scores={k:ent([apply(g,src[k]) for g in candidates]) for k in pool if k not in seen}
                    maximum=max(scores.values());expected=min(k for k in scores if maximum-scores[k]<=1e-12)
                require(i==expected,"restricted exact information gain")
                checks+=1
            candidates=[g for g in candidates if apply(g,src[i])==dst[i]]
            seen.append(i)
            require(bool(candidates),"perfect case inconsistent")
            if n in records:
                record=records[n]
                require(len(candidates)==record['candidate_count'],"posterior cardinality")
                pred=[ref_vote(apply(g,src[x]) for g in candidates) for x in test]
                require(pred==record['predictions']['posterior_map'],"independent group posterior predictions")
                checks+=len(test)+1
    return checks

def main():
    out=pathlib.Path(sys.argv[1]);config=json.loads(pathlib.Path(sys.argv[2]).read_text())
    cases=json.loads((out/'cases.json').read_text());summary=json.loads((out/'summary.json').read_text())
    require(len(cases)==sum(len(v) for v in config['family_seeds'].values()),"case inventory")
    require(len({(c['seed'],c['family']) for c in cases})==len(cases),"duplicate cases")
    require(hashlib.sha256((out/'cases.json').read_bytes()).hexdigest()==summary['cases_sha256'],"cases hash")
    require({(c['family'],c['seed']) for c in cases}=={(f,s) for f,seeds in config['family_seeds'].items() for s in seeds},'missing or extra seed')
    checks=0;events=0;group_checks=0;empty=0;historical_pairs=set()
    for c in cases:
        seed=c['seed'];family=c['family'];pool=c['pool'];test=c['test']
        require(config['splits'][str(seed)]=={'pool':pool,'test':test},"locked split drift")
        require(len(set(pool))==48 and len(set(test))==16 and not set(pool)&set(test),"split leakage")
        require(c['test_label_mutation']=='PASS',"label mutation test missing")
        src=c['source']['messages'];dst=c['target']['messages'];dec=c['target']['decoder']
        require(all(len(x)==64 and all(isinstance(z,int) and 0<=z<64 for z in x) for x in (src,dst,dec)),"invalid code")
        if family in ('historical_selected_perfect','synthetic_perfect_control'):
            key=(c['source']['id'],c['target']['id']);require(key not in historical_pairs,"duplicate ordered pair");historical_pairs.add(key)
            group_checks+=check_restricted(c)
        if family=='fresh_reward_only':
            events+=check_training(c['source'],out)+check_training(c['target'],out)
        for selector,m in c['methods'].items():
            order=m['order'];require(len(order)==24 and len(set(order))==24 and set(order)<=set(pool),"anchor integrity")
            if selector=='random':
                rng=random.Random(seed+800000);remaining=list(pool)
                for k in order:
                    require(k==rng.choice(remaining),"random selection replay");remaining.remove(k)
            if selector=='diversity':
                seen=[]
                for k in order:
                    scores={x:min((d(src[x],src[y]) for y in seen),default=0) for x in pool if x not in seen}
                    require(k==min(scores,key=lambda x:(-scores[x],x)),"diversity selection replay");seen.append(k)
            require([r['anchors'] for r in m['records']]==config['anchor_budgets'],"budget schedule")
            for r in m['records']:
                n=r['anchors'];require(r['grounding_bits']==18*n,"bit accounting")
                if r['candidate_count']==0: empty+=1
                anchors=order[:n]
                for adapter,pred in r['predictions'].items():
                    require(len(pred)==16 and all(0<=v<64 for v in pred),"prediction shape")
                    if adapter=='nearest_neighbor':
                        expected=[]
                        for x in test:
                            dist=[d(src[x],src[y]) for y in anchors];best=min(dist)
                            expected.append(ref_vote(dst[y] for y,z in zip(anchors,dist) if z==best))
                        require(pred==expected,"nearest neighbor replay")
                    if adapter=='constant':
                        require(pred==[ref_vote(dst[y] for y in anchors)]*16,"constant control replay")
                    if adapter=='no_pair':
                        require(pred==[0]*16,"no-pair control replay")
                    exact=sum(dst[x]==p for x,p in zip(test,pred))/16
                    task=sum(dec[p]==x for x,p in zip(test,pred))/16
                    attr=sum(3-d(dec[p],x) for x,p in zip(test,pred))/48
                    require(r['metrics'][adapter]=={'exact_message':exact,'exact_task':task,'attribute_task':attr},"metric replay")
                    checks+=3
                if r['candidate_count']==0:
                    require(r['predictions']['posterior_map']==r['predictions']['nearest_neighbor'],"misspecified posterior fallback")
    result={'result':'PASS','cases':len(cases),'metric_comparisons':checks,'exact_group_checks':group_checks,'training_events_replayed':events,'empty_posterior_records':empty,'scope':'independent reference code, same runner; no attested independent provider or formal proof checker'}
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print('M1_CONFIRM_VERIFY '+json.dumps(result,separators=(',',':')),flush=True)
if __name__=='__main__':
    main()
