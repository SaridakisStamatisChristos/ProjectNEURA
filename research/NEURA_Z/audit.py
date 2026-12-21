"""Fresh process. Recheck records using a different forward and lookup path."""
from scenes import *
from agents import Policy

def load(s,name):
    with np.load(ROOT/f'{s}-{name}.npz') as f:return dict(f)

def replay(s):
    tape=load(s,'evaluation')
    row=json.loads((ROOT/f'{s}-row.json').read_text())
    bank0=bank()
    train,_,held=split(s)
    for label,items,salt in [('f',train,20),('v',held,40)][:1 if s in PILOT else 2]:
        tag=label+'_'
        tray=tape[tag+'tray']
        t=tape[tag+'target']
        assert np.array_equal(np.sort(t),np.repeat(items,64))
        assert np.all(np.sort(tray,axis=1)==np.arange(64))
        goal=np.where(t[:,None]==tray)[1]
        for k,y in tape.items():
            if k.startswith(tag+'y_'):
                assert np.count_nonzero(y==goal)/len(t)==row[tag+k[len(tag)+2:]],k
        order=rng(s,salt+4).permutation(len(t))
        # Substitute arbitrary cache addresses. Only images travel into the neural projection.
        remap=rng(s,990+salt).permutation(64)
        for arm in (*ARMS,'half'):
            d=load(s,'3' if arm=='half' else arm)
            def actor(role):
                agent=Policy(role,[s,999],{'half':'3','skew':'3','binary':'6'}.get(arm,arm))
                for k in agent.w:
                    agent.w[k]=d[role+('_half_' if arm=='half' else '_')+k]
                return agent
            rec=actor('receiver')
            rec.bank=bank0[remap]
            addresses=remap.argsort()[tray]
            def check(msg,key):
                assert np.array_equal(rec.select(addresses,msg,False),tape[tag+'y_'+key]),(s,key)
            if arm=='silent':m=np.zeros((len(t),3),'u1')
            else:
                sender=actor('sender')
                m=sender.emit(bank0,False)[t]
                check(m[order],arm+'_shuffle')
            assert np.array_equal(m,tape[tag+'m_'+arm])
            check(m,arm)
            if arm!='3':continue
            check(np.zeros_like(m),'delete')
            distances=np.linalg.norm(bank0[:,None]-bank0[train],axis=2)
            known=sender.emit(bank0,False)[train]
            check(known[distances.argmin(1)[t]],'near')
            counts=np.bincount(d['log'][:,0],minlength=64)
            for name in ['lookup','frequency']:
                if name=='lookup':tokens,ids=known,train
                else:tokens,ids=d['log'][:,1:4],d['log'][:,0]
                packet=tokens@[16,4,1]
                observed=m@[16,4,1]
                for code in np.unique(observed):
                    ix=observed==code
                    hits=ids[packet==code]
                    chosen=np.bincount(hits).argmax() if len(hits) else counts.argmax()
                    assert np.all(tray[ix,tape[tag+'y_'+name][ix]]==chosen)
    return True

if __name__=='__main__':
    group=PILOT if sys.argv[1]=='pilot' else TEST
    assert all(replay(s) for s in group)
    print('PASS fresh-process replay, remapped cache, alternative nearest and packet lookup',len(group))
