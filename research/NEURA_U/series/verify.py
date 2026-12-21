"""Recompute all scores using an alternate frozen policy implementation."""
import json,sys,hashlib
import numpy as np
from pathlib import Path
from train import ARMS,stream,check
from evaluate import parts
from edits import key

def send(w,bank,arm):
    h=np.tanh(bank@w['sender_image'])
    result=[]
    for i in range(1 if arm=='flat' else int(arm)):
        digit=(h@w['sender_out']).argmax(1)
        if arm=='flat':return np.array([list(map(int,np.base_repr(k,4).zfill(3))) for k in digit])
        result.append(digit)
        h=np.tanh(h@w['sender_rec']+w['sender_token'][digit])
    return np.array(result).T

def receive(w,bank,m,tray):
    x=np.tanh(bank@w['receiver_image'])
    h=np.zeros((len(m),32),dtype='f')
    for tok in m.T:
        h=np.tanh(h@w['receiver_rec']+w['receiver_token'][tok])
    scores=h@x.T
    return scores[np.arange(len(m))[:,None],tray].argmax(1)

def validate_log(log,t,tray,width):
    assert log.dtype==np.uint8 and log.shape==(len(t),width+3)
    assert np.array_equal(log[:,0],t) and log[:,1:-2].max()<4
    assert log[:,-2].max()<64
    truth=(tray==t[:,None]).argmax(1)
    assert np.array_equal(log[:,-1],truth==log[:,-2])

def inspect(root,s,bank):
    tr,dev,test=parts(s)
    t,tray=map(np.concatenate,zip(*stream(s,200000)))
    assert set(t)==set(tr)
    agents={}
    row={}
    for arm in ARMS:
        with np.load(root/f'{s}-{arm}.npz') as ar:w=dict(ar)
        log=w.pop('log')
        validate_log(log,t,tray,3 if arm in ('flat','silent') else int(arm))
        if arm=='silent':assert not log[:,1:4].any()
        if arm=='3':
            sample=log.copy()
            sample[0,-1]^=1
            try:validate_log(sample,t,tray,3)
            except AssertionError:pass
            else:raise AssertionError('reward tamper')
            hist=np.bincount((log[:,1:4]@[16,4,1])*64+t,minlength=4096).reshape(64,64)
        row[arm+'_curve']=log[:,-1].reshape(20,-1).mean(1).tolist()
        agents[arm]=w
    with np.load(root/f'{s}-eval.npz') as ar:obs=dict(ar)
    edit=(root/f'{s}-edit.json').read_bytes()
    assert hashlib.sha256(edit).hexdigest()==json.load(open(root/'edits.json'))[str(s)]
    rules=json.loads(edit)
    row['size']=rules['size']
    for phase,ids in [('f',tr),('fresh',tr),('v',test)]:
        def get(k):return obs[phase+'_'+k]
        target=get('target')
        a=get('tray')
        n=len(a)
        assert np.array_equal(target,np.tile(ids,64))
        assert np.all(np.sort(a,axis=1)==np.arange(64))
        def choice(k):return a[np.arange(n),get(k)]
        for label in obs:
            if not label.startswith(phase+'_') or not label.endswith('msg'):continue
            k=label[len(phase)+1:-3]
            m=get(k+'msg')
            assert m.max()<4
            if k in ARMS:
                if k=='silent':assert not m.any()
                else:assert np.array_equal(send(agents[k],bank[target],k),m)
            if k=='shuffle':
                assert sorted(map(bytes,m))==sorted(map(bytes,get('3msg')))
            if k=='constant':assert not m.any()
            pred=receive(agents.get(k,agents['3']),bank,m,a)
            assert np.array_equal(pred,get(k)),(s,phase,k)
            if k[0] not in 'xy':row[phase+'_'+k]=float(np.mean(choice(k)==target))
        if phase=='f':
            cnt=np.bincount(get('3msg')@[16,4,1],minlength=64)
            row['occupied']=int(np.count_nonzero(cnt))
            row['largest']=float(cnt.max()/n)
            for k in range(1,5):
                assert row['f_'+str(k)]<=min(1,4**k/40)
        if phase!='v':continue
        msg=get('3msg')
        lib=send(agents['3'],bank[tr],'3')
        nn=np.linalg.norm(bank[test,None]-bank[tr],axis=2).argmin(1)
        assert np.array_equal(get('nearmsg'),np.tile(lib[nn],(64,1)))
        ix=msg@[16,4,1]
        mode=np.where(hist.sum(1),hist.argmax(1),hist.sum(0).argmax())
        assert np.array_equal(choice('frequency'),mode[ix])
        row['v_frequency']=float(np.mean(choice('frequency')==target))
        row['coverage']=0.
        for axis in ['x','y']:
            goal=get(axis+'goal')
            assert set(goal)==set(test)
            expect=msg.copy()
            for j,(u,v) in enumerate(zip(target,goal)):
                k=key(int(u),int(v))
                assert k and k.startswith(axis)
                for pos,value in rules['table'].get(k,[]):expect[j,pos]=value
            assert np.array_equal(expect,get(axis+'editmsg'))
            h=(expect!=msg).sum(1)
            assert np.array_equal(h,(get(axis+'noisemsg')!=msg).sum(1))
            row['coverage']+=float(np.mean(h>0))/2
            for name in ['edit','noise','other']:
                k=axis+name
                changed=(get(k+'msg')!=msg).any(1)
                ok=(choice('3')==target)&changed&(choice(k)==goal)
                row[name]=row.get(name,0)+float(ok.mean())/2
    row['U3']=row['f_3']-max(row['f_silent'],row['f_shuffle'])
    row['V1']=row['v_3']-max(.5,row['v_silent'],row['v_shuffle'],row['v_flat'],row['v_near'],row['v_frequency'])
    row['V3']=row['edit']-max(row['noise'],row['other'])
    return row

if __name__=='__main__':
    bank=check()
    root=Path(sys.argv[1])
    for s in map(int,sys.argv[2:]):
        row=inspect(root,s,bank)
        (root/f'{s}-row.json').write_text(json.dumps(row,indent=2)+'\n')
        print(s,row['U3'],row['V1'],row['V3'],flush=True)
