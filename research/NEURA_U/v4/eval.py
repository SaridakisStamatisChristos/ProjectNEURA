from run import *
from verify import send,receive,validate_log
from train import aligned,reference
from world import T

def observe(ids,rng,change):
    x=render(ids,rng)
    if change=='lighting':
        x=np.where(x==0,0,np.where(x>174,184,112)).astype('u1')
    elif change=='texture':
        x=np.where(x==0,0,np.where(x>174,140,230)).astype('u1')
    assert np.array_equal(aligned(x),reference(x))
    return aligned(x)

def evaluate(s,k):
    path=Path(f'v4/data/{s}-{k}.npz')
    with np.load(path) as ar:w=dict(ar)
    tr,dev,test=parts(s,k)
    t,a=stream_for(s,k)
    assert a.shape==(50000,40) and np.all(np.diff(np.sort(a,axis=1),axis=1)>0)
    assert set(t)==set(tr) and set(a.ravel())==(set(range(64)) if k=='exposed' else set(tr))
    assert np.all((a==t[:,None]).sum(1)==1)
    validate_log(w['log'],t,a,3)
    roles=[]
    for role in ('sender','receiver'):
        obj=Policy(role,71,'3')
        obj.w={key:w[role+'_'+key] for key in obj.w}
        roles.append(obj)
    sender,listener=roles
    data={}
    result={}
    for phase,ids in [('f',tr),('v',test)]:
        target=np.tile(ids,64)
        a=trays(target,np.random.default_rng([s,904]))
        data[phase+'_target']=target
        data[phase+'_tray']=a
        for change in ['base','layout','lighting','texture']:
            tray=a[:,::-1] if change=='layout' else a
            rng=np.random.default_rng([s,905])
            bank=observe(np.arange(64),rng,change)
            x=observe(target,rng,change)
            assert np.array_equal(x,bank[target])
            for start in range(0,len(a),128):
                sub=tray[start:start+128]
                assert np.array_equal(observe(sub,rng,change),bank[sub.ravel()])
            listener.bank=bank
            msg=sender.emit(x,False)
            pred=listener.select(tray,msg,False)
            assert np.array_equal(msg,send(w,x,'3'))
            assert np.array_equal(pred,receive(w,bank,msg,tray))
            key=phase+'_'+change
            data[key]=np.column_stack([msg,pred]).astype('u1')
            result[key]=float(np.mean(tray[np.arange(len(target)),pred]==target))
    out=path.with_name(path.stem+'-eval.npz')
    if out.exists():
        with np.load(out) as ar:
            for name,val in data.items():assert np.array_equal(val,ar[name])
    else:np.savez_compressed(out,**data)
    return result

if __name__=='__main__':
    rows={}
    for k in arms:
        rows[k]=[evaluate(s,k) for s in range(14301,14306)]
        print(k,{col:np.mean([r[col] for r in rows[k]]).item() for col in rows[k][0]},flush=True)
    for k in ('exposed','regular'):
        print(k,'minus hidden',[[round(u[col]-v[col],6) for u,v in zip(rows[k],rows['hidden'])] for col in ('f_base','v_base')])
    p=Path('v4/results.json')
    if not p.exists():p.write_text(json.dumps(rows,indent=2)+'\n')
    assert json.loads(p.read_text())==rows
