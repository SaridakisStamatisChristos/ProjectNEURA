"""M1 confirmation. Reuse unchanged pilot mechanisms; new fixed splits and seed batches."""
from m1_pilot import *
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
            selected=[i for i,r in enumerate(rows) if r['perfect'] or (stem=='modular_factor_shaped' and 211<=r['seed']<=230)]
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
                if stem=='modular_factor_shaped' and 211<=row['seed']<=230:
                    unselected.append(rec)
    if len(perfect)!=7 or len(unselected)!=20:
        raise ValueError(f"historical population mismatch {len(perfect)} {len(unselected)}")
    return perfect,sorted(unselected,key=lambda r:int(r['id'].split(':')[-1]))

def perfect_control(seed):
    r=random.Random(seed)
    perm=r.sample(range(3),3); maps=[r.sample(range(4),4) for _ in range(3)]
    msg=[pack([maps[j][s[k]] for j,k in enumerate(perm)]) for s in STATES]
    dec=[0]*64
    for x,m in enumerate(msg): dec[m]=x
    return {'id':'engineered_perfect:'+str(seed),'messages':msg,'decoder':dec}

def main():
    config=json.loads(pathlib.Path(sys.argv[1]).read_text())
    archive=pathlib.Path(sys.argv[2]);out=pathlib.Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();perfect,other=historical_codes(archive)
    ordered_pairs=list(itertools.permutations(range(len(perfect)),2));random.Random(5100).shuffle(ordered_pairs)
    cases=[]
    for j,seed in enumerate(config['seeds']):
        split=config['splits'][str(seed)];pool=split['pool'];test=split['test']
        families={'historical_selected_perfect':[perfect[k] for k in ordered_pairs[j+5]],
                  'fresh_reward_only':[learned(seed+off,config['training']['episodes'],config['training']['exploration'],out) for off in (100000,200000)],
                  'synthetic_nonbijective':[engineered(seed+off,'nonbijective') for off in (400000,500000)],
                  'synthetic_nonpositional':[engineered(seed+off,'nonpositional') for off in (600000,700000)],
                  'synthetic_perfect_control':[perfect_control(seed+off) for off in (900000,1000000)]}
        if seed in config['family_seeds']['historical_unselected']:
            families['historical_unselected']=other[2*j:2*j+2]
        for family,(source,target) in families.items():
            src=source['messages'];dst=target['messages'];dec=target['decoder']
            bijective=family in ('historical_selected_perfect','synthetic_perfect_control')
            methods={s:simulate(src,dst,dec,pool,test,s,seed+800000,bijective,config['anchor_budgets']) for s in config['selectors']}
            altered=dst.copy()
            for x in test: altered[x]=(altered[x]+1)%64
            for s,m in methods.items():
                changed=simulate(src,altered,dec,pool,test,s,seed+800000,bijective,config['anchor_budgets'])
                if changed['order']!=m['order'] or [r['predictions'] for r in changed['records']]!=[r['predictions'] for r in m['records']]:
                    raise ValueError("held-out label leakage")
            case={'seed':seed,'family':family,'source':source,'target':target,'pool':pool,'test':test,'methods':methods,'test_label_mutation':'PASS'}
            cases.append(case)
            print('M1_CONFIRM_CASE '+json.dumps(case,separators=(',',':')),flush=True)
    (out/'cases.json').write_text(json.dumps(cases,separators=(',',':'))+'\n')
    summary={}
    for family in config['families']:
        subset=[c for c in cases if c['family']==family];summary[family]={}
        if [c['seed'] for c in subset]!=config['family_seeds'][family]:raise ValueError("missing seed")
        for n in config['anchor_budgets']:
            summary[family][str(n)]={}
            for selector in config['selectors']:
                records=[next(r for r in c['methods'][selector]['records'] if r['anchors']==n) for c in subset]
                summary[family][str(n)][selector]={metric:sum(r['metrics']['posterior_map'][metric] for r in records)/len(records) for metric in ('exact_message','exact_task','attribute_task')}
    result={'gate':'M1','phase':config['phase'],'cases':len(cases),'seeds':config['seeds'],'duration_seconds':time.monotonic()-started,
            'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'python':sys.version,'platform':platform.platform(),
            'cpu':platform.processor(),'source_sha256':sha(pathlib.Path(__file__).read_bytes()),'pilot_mechanisms_sha256':sha(pathlib.Path(__file__).with_name('m1_pilot.py').read_bytes()),'config_sha256':sha(pathlib.Path(sys.argv[1]).read_bytes()),
            'archive_sha256':sha(archive.read_bytes()),'cases_sha256':sha((out/'cases.json').read_bytes()),'summary':summary,
            'limitations':['Historical pairs descriptive, correlated or limited population','Fresh trained pairs not process isolated, alignment holdout only','Engineered perfect family is model-correctness control, not emergence','Paired grounding; positional hypothesis may fail']}
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print('M1_CONFIRM_SUMMARY '+json.dumps(result,separators=(',',':')),flush=True)

if __name__=='__main__':
    main()
