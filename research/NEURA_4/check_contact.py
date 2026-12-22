from spontaneous import *
import json


def verify(log,mode):
    known,need,target,when,scout,mark,sent,accepted,reply,answered,action,win,priority=log[:,:,:13].transpose(2,0,1)
    assert (scout!=I).all() and (scout<N).all()
    assert np.array_equal(sent,(when<4)&(mark<8))
    assert (action[known==1]==target[known==1]).all()
    assert np.array_equal(np.sort(priority),np.broadcast_to(I,priority.shape))
    assert (accepted<=sent).all() and (answered<=accepted).all()
    assert ((reply==4)|((reply>when)&(accepted==1))).all()
    assert (reply[answered==1]<4).all()
    assert (log[:,:,13:][answered==0]==8).all()
    if mode=='mute':
        assert (log[:,:,13:]==8).all()
    else:
        assert np.array_equal(answered,log[:,:,13]<8)
    if mode=='silent':
        assert not sent.any()
    if mode=='forced':
        assert (when==0).all() and (reply[accepted==1]==1).all()
    for j in I:
        inbox=(scout==j)&(sent==1)
        winner=(scout==j)&(accepted==1)
        assert np.array_equal(winner.sum(1),inbox.any(1))
        assert np.array_equal(np.where(inbox,when,5).min(1),np.where(winner,when,5).min(1))
    for j in range(4):
        ok=(action==j)&(target==j)
        order=np.where(ok,priority,99).argsort(1).argsort(1)
        assert np.array_equal(ok&(order<3),(target==j)&(win==1))


def metrics(log):
    known,need,target,when,scout,mark,sent,accepted,reply,answered,action,win,priority=log[:,:,:13].transpose(2,0,1)
    hidden=known==0
    eligible=(accepted==1)&(when<3)
    def rate(x,mask):
        return float(x[mask].mean()) if mask.any() else None
    return dict(ask_hidden=rate(sent,hidden),ask_known=rate(sent,~hidden),
        early=rate(when==0,sent==1),admitted=rate(accepted,sent==1),
        reply_choice=rate(reply<4,eligible),received=rate(answered,hidden),
        correct_hidden=rate(action==target,hidden),harvest=float(win.mean()),
        net=float((win-COST*(sent+(reply<4))).mean()),
        requests=int(sent.sum()),answers=int(answered.sum()))


def check(seed,arm,replay=False):
    folder=ROOT/f'{seed}-{arm}'
    state=load(folder/'state.npz')
    logs=load(folder/'logs.npz')
    assert state['days']==27000+TRAIN
    for key in POLICY:
        assert np.isfinite(state[key]).all()
    d=restore(seed)
    d.update(state)
    for m,log in logs.items():
        verify(log,m)
        if m=='train':
            assert len(log)==TRAIN
            continue
        assert len(log)==TEST
        np.testing.assert_array_equal(log[:,:,[0,12]],logs['free'][:,:,[0,12]])
        if replay:
            e={k:v.copy() for k,v in d.items()}
            if m=='initial':
                for key in POLICY[:3]:
                    e[key].fill(0)
            np.testing.assert_array_equal(log,run(e,seed,m,arm=='shared'))
    logs['first']=logs['train'][:500]
    logs['last']=logs['train'][-500:]
    return logs


if __name__=='__main__':
    if len(sys.argv)>1:
        check(int(sys.argv[1]),sys.argv[2],True)
    else:
        results={}
        for arm in ('shared','individual'):
            rows={s:check(s,arm) for s in SEEDS}
            results[arm]={str(s):{m:metrics(v) for m,v in l.items()} for s,l in rows.items()}
            results[arm]['pooled']={m:metrics(np.concatenate([l[m] for l in rows.values()])) for m in rows[40701]}
            print(arm,json.dumps(results[arm]['pooled'],indent=1))
        content=json.dumps(results,indent=2)+'\n'
        path=Path('contact.json')
        if path.exists():
            assert path.read_text()==content
        else:
            path.write_text(content)
