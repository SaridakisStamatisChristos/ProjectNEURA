from learn import *
from verify import send,receive,validate_log

def archive(s,k):
    with np.load(root/f'{s}-{k}.npz') as ar:return dict(ar)

def check():
    for s in seeds:
        t,a=map(np.concatenate,zip(*stream(s,50000)))
        tr,test=split(s)
        assert np.all(np.sort(a,axis=1)==tr) and set(t)==set(tr)
        for k in ('3','whole'):
            w=archive(s,k)
            assert all(np.isfinite(v).all() for v in w.values())
            assert w['log'][:,-2].max()<32
            validate_log(w['log'],t,a,3)

def choices(w,k,bank,x,a,s):
    roles=[]
    for role in ['sender','receiver']:
        p=Whole(role,1) if k=='whole' else Policy(role,1,'3')
        p.w={key:w[role+'_'+key] for key in p.w}
        roles.append(p)
    sender,listener=roles
    listener.bank=bank
    m=sender.emit(x,False)
    assert np.array_equal(m,send(w,x,'flat' if k=='whole' else '3'))
    for name,q in [('base',m),('shuffle',np.random.default_rng([s,909]).permutation(m)),('constant',np.zeros_like(m))]:
        act=listener.select(a,q,False)
        if k=='3':alt=receive(w,bank,q,a)
        else:
            codes=16*q[:,0]+4*q[:,1]+q[:,2]
            image=np.tanh(bank@w['receiver_image'])
            scores=image@w['receiver_lookup'].T
            alt=scores[a,codes[:,None]].argmax(1)
        assert np.array_equal(act,alt)
        yield name,q,act

def evaluate(s,bank):
    row={}
    data={}
    for phase,ids in zip(('f','v'),split(s)):
        t=np.tile(ids,64)
        rng=np.random.default_rng([s,904])
        perm=rng.permuted(np.tile(np.arange(64,dtype='u1'),(len(t),1)),axis=1)
        other=perm[perm!=t[:,None]].reshape(len(t),63)[:,:31]
        a=rng.permuted(np.column_stack([other,t]).astype('u1'),axis=1)
        assert np.all((a==t[:,None]).sum(1)==1)
        r=np.random.default_rng([s,905])
        x=features(render(t,r))
        assert np.array_equal(x,bank[t])
        for block in np.split(a,16):
            assert np.array_equal(features(render(block,r)),bank[block.ravel()])
        data[phase+'_t']=t
        data[phase+'_a']=a
        for k in ('3','whole'):
            for name,q,act in choices(archive(s,k),k,bank,x,a,s):
                key=f'{phase}_{k}_{name}'
                data[key]=np.column_stack([q,act]).astype('u1')
                row[key]=float(np.mean(a[np.arange(len(t)),act]==t))
                assert row[key]==float(np.mean((a==t[:,None]).argmax(1)==act))
        for divisor in [1,4,16]:
            def pair(v):
                v=v.astype(int)
                return v//(divisor*4)*divisor+v%divisor
            eligible=np.isin(a,ids)&(pair(a)==pair(t[:,None]))
            n=eligible.sum(1)
            assert set(n)<={1,2}
            row[f'{phase}_pair_{divisor}']=float(np.mean(1/n))
    dest=root/f'{s}-eval.npz'
    if dest.exists():
        with np.load(dest) as ar:
            for k,v in data.items():assert np.array_equal(v,ar[k])
    else:np.savez_compressed(dest,**data)
    return row

if __name__=='__main__':
    bank=seal()
    check()
    rows=[evaluate(s,bank) for s in seeds]
    means={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    wins=sum(r['f_3_base']>r['f_3_shuffle'] for r in rows)
    advance=wins>=4 and means['f_3_base']-means['f_3_shuffle']>=.1
    result=dict(rows=rows,means=means,wins=wins,advance=advance)
    p=Path('triples/results.json')
    if not p.exists():p.write_text(json.dumps(result,indent=2)+'\n')
    assert result==json.loads(p.read_text())
    print(means,wins,advance)
