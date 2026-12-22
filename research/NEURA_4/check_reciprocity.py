from reciprocity import *
from check_contact import verify
import json


def histories(log,last,rep):
    last,rep=last.copy(),rep.copy()
    for day in log:
        scout=day[:,4].astype(int)
        assert np.array_equal(last[scout,I],day[:,17])
        assert np.array_equal(rep[scout,I],day[:,18])
        send=np.flatnonzero(day[:,6])
        key=(send,scout[send])
        outcome=2*day[send,9]-1
        last[key]=outcome
        rep[key]+=.25*(outcome-rep[key])
    return last,rep


def probe(log,state):
    # Recompute the exact probability of a scheduled response, holding the
    # requester, arrival time and reputation before the last contact fixed.
    day,client=np.where((log[:,:,7]==1)&(log[:,:,3]<3)&(log[:,:,17]!=0))
    events=log[day,client]
    scout=events[:,4].astype(int)
    when=events[:,3].astype(int)
    z=state['reply'][scout,when]
    alternatives=(np.exp(z[:,:4])*(np.arange(4)>when[:,None])).sum(1)
    prior=events[:,18]-.25*events[:,17]
    def probability(sign):
        decline=z[:,4]+state['identity'][scout,client]+state['social'][scout,0]*sign
        decline+=state['social'][scout,1]*(prior+.25*sign)
        return alternatives/(alternatives+np.exp(decline))
    diff=probability(1)-probability(-1)
    return dict(n=len(events),after_help=probability(1).mean(),after_miss=probability(-1).mean(),
                gap=diff.mean(),positive_agents=int((state['social'][:,0]+.25*state['social'][:,1]<0).sum()))


def summary(log):
    known,need,target,when,scout,mark,sent,accepted,reply,answered,action,win,priority=log[:,:,:13].transpose(2,0,1)
    ok=(accepted==1)&(when<3)
    def rate(mask):
        return (reply[mask]<4).mean() if mask.any() else None
    prior=log[:,:,17]
    return dict(replies=rate(ok),helped=rate(ok&(prior==1)),missed=rate(ok&(prior==-1)),
                prior_help_n=int((ok&(prior==1)).sum()),prior_miss_n=int((ok&(prior==-1)).sum()),
                request=sent[known==0].mean(),accuracy=(action==target)[known==0].mean(),
                harvest=win.mean(),net=(win-COST*(sent+(reply<4))).mean())


def audit(seed,arm,replay):
    path=ROOT/f'{seed}-{arm}'
    state=load(path/'state.npz')
    logs=load(path/'logs.npz')
    assert state['days']==33000+TRAIN
    for key in KEYS:
        assert np.isfinite(state[key]).all()
    if arm=='blind':
        assert not state['social'].any() and not state['seek'].any()
        assert np.array_equal(logs['free'],logs['erase']) and np.array_equal(logs['free'],logs['shuffle'])
    for mode,log in logs.items():
        verify(log[:,:,:17],mode)
        assert np.isfinite(log).all()
        if mode=='train':
            zero=np.zeros((N,N))
            a,b=histories(log,zero,zero)
            assert np.array_equal(a,state['last']) and np.array_equal(b,state['rep'])
        else:
            histories(log,state['last'],state['rep'])
            assert np.array_equal(log[:,:,[0,12]],logs['free'][:,:,[0,12]])
            if replay:
                d=resume(seed)
                d.update({k:v.copy() for k,v in state.items()})
                np.testing.assert_array_equal(run(d,seed,mode,arm),log)
    logs.update(first=logs['train'][:500],last=logs['train'][-500:])
    return logs,probe(logs['free'],state)


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(int(sys.argv[1]),sys.argv[2],True)
    else:
        results={}
        for arm in ARMS:
            rows={s:audit(s,arm,False) for s in SEEDS}
            data={s:{**{m:summary(v) for m,v in l.items()},'probe':p} for s,(l,p) in rows.items()}
            data['pooled']={m:summary(np.concatenate([l[m] for l,p in rows.values()])) for m in rows[40701][0]}
            probes=[p for l,p in rows.values()]
            data['pooled']['probe']={k:float(np.average([p[k] for p in probes],weights=[p['n'] for p in probes]))
                                      for k in ('after_help','after_miss','gap')}
            for key in ('n','positive_agents'):
                data['pooled']['probe'][key]=sum(p[key] for p in probes)
            results[arm]=data
        path=Path('reciprocity.json')
        content=json.dumps(results,indent=2,allow_nan=False)+'\n'
        if path.exists():
            assert path.read_text()==content
        else:
            path.write_text(content)
