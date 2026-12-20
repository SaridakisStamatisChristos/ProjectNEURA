"""Reconstruct choices and metrics from the observer trace without learning code."""
import math,random,statistics as st
from collections import Counter
import numpy as np

def stream(data,stress):
    assert sorted(data['sensor'])==list(range(16))
    seen,tags=set(),set()
    starts=[0,8,0,0,0,0] if stress else [0,0,4,8,0,0]
    lengths=[8,8,8,16,4,4] if stress else [4,8,8,8,4,8]
    assert len(data['phases'])==6
    for p,start,n in zip(data['phases'],starts,lengths):
        active=set(range(start,start+n))
        assert p['active']==sorted(active) and p['new']==sorted(active-seen)
        seen.update(active)
        for key in ('train','dev','test','tail'):
            ids=[i for i,t in p[key]]
            if key=='train':assert set(ids)==active and len(ids)==n+16*stress
            elif key=='tail':assert ids==([i for i,t in p['train']] if stress else [])
            else:assert ids==sorted(seen)
            for i,t in p[key]:
                assert t not in tags and 0<=t<2**64
                tags.add(t)
        assert all(sum(i==y for i in active)==1 for y in active)
    return len(tags)

def dictionaries(g,seed,raw,data):
    sensor=data['sensor']
    scores={}
    for name,stages in raw.items():
        typ=name.split('_')[0].rstrip('0123456789')
        k=int(name.split('_')[0][len(typ):])
        replay=int(name[-1])
        rng=random.Random(seed+305)
        hashes=[rng.randrange(k) for _ in range(16)]
        last,code,used,prev={}, {}, set(), {}
        decoder=[0]*16
        seq=0
        scores[name]=[]
        assert len(stages)==6
        for t,(stage,p) in enumerate(zip(stages,data['phases'])):
            old=len(used)
            order=(list(range(replay)) if t else [])+[i for i,_ in p['train']]
            assert order==[i for i,m in stage['train']]
            for i,m in stage['train']:
                seq+=1
                x=sensor[i]
                if typ=='identity':expected=i
                elif typ=='fixed':expected=hashes[x]
                elif x in code:expected=code[x]
                elif typ=='random':expected=rng.randrange(k)
                elif len(code)==k:
                    victim=min(code,key=last.get)
                    expected=code.pop(victim)
                else:expected=rng.choice([a for a in range(k) if a not in code.values()])
                assert expected==m and 0<=m<k
                if typ!='identity':code[x]=m
                last[x]=seq
                decoder[m]=i
                used.add(m)
            assert decoder==stage['decoder'] and code==dict(stage['table'])
            for split in ('dev','test','tail'):
                assert [v[0] for v in stage[split]]==[i for i,_ in p[split]]
                for i,m,y in stage[split]:
                    assert m==(i if typ=='identity' else code.get(sensor[i],0)) and y==decoder[m]
            wire={i:m for i,m,y in stage['test']}
            hit={i:int(i==y) for i,m,y in stage['test']}
            def mean(ids):return st.mean(hit[i] for i in ids) if ids else None
            active=p['active']
            counts=Counter(wire[i] for i in active)
            H=-sum((n/len(active))*math.log2(n/len(active)) for n in counts.values())
            grow=len(used)-old
            s=stage['metrics']
            expected=dict(accuracy=mean(active),utility=mean(active)-.02-.01*grow,
                entropy=H,changes=sum(wire[i]!=prev[i] for i in prev),first=mean(range(4)),
                forgetting=1-mean(range(4)),old=mean(prev),new=mean(p['new']),growth=grow,
                occupied=len(used),used=len(counts),collisions=len(active)-len(counts),
                teach_bits=8*len(order),tail=mean([i for i,_ in p['tail']]))
            for key,v in expected.items():
                assert (v is None and s[key] is None) or abs(v-s[key])<1e-12
            assert s['accuracy']<=min(1,k/len(active))
            prev=wire
            scores[name].append(s)
    return scores

def pairs(raw):
    result=[]
    assert len(raw)==2
    for stage,size in zip(raw,[3,4]):
        hold=stage['hold']
        assert sorted(i%4 for i in hold)==list(range(4)) and [i//4 for i in hold]==list(range(4))
        tr=stage['train']
        assert tr==[i for i in range(16) if i not in hold and max(divmod(i,4))<size]
        assert all(set(divmod(i,4)[j] for i in tr)==set(range(size)) for j in (0,1))
        ts=stage['trials']
        inv,sh=stage['inventory'],stage['shuffle']
        assert sorted(inv)==sorted(sh)==list(range(16))
        def decode(m):
            return sum(scale*int(np.argmax(head[1][tok])) for scale,head,tok in
                       zip([4,1],stage['heads'],divmod(m,4)))
        for i in range(16):
            m=sum(scale*int(np.argmax(np.add(w[i//4],w[4+i%4]))) for scale,(w,d) in zip([4,1],stage['heads']))
            h=inv[i] if i in tr else inv[tr[0]]
            for arm,(a,b) in dict(structured=(m,decode(m)),oracle=(i,i),holistic=(h,inv.index(h)),
                    shuffled=(sh[m],decode(sh[m])),substitute=((m+4)%16,decode((m+4)%16))).items():
                assert (ts[arm][0][i],ts[arm][1][i])==(a,b)
        metrics={}
        for arm,(msg,pred) in ts.items():
            def acc(ids):return st.mean(int(pred[i]==i) for i in ids)
            metrics[arm]=dict(held=acc(hold),trained=acc(tr),fourth=acc([i for i in range(16) if 3 in divmod(i,4)]),
                attribute=st.mean(int(divmod(pred[i],4)[j]==divmod(i,4)[j]) for i in hold for j in (0,1)),
                reuse=st.mean(int(msg[i] in [msg[u] for u in tr]) for i in hold),
                slot_reuse=st.mean(int(divmod(msg[i],4)[j] in {divmod(msg[u],4)[j] for u in tr}) for i in hold for j in (0,1)),
                ambiguity=16-len(set(msg)))
        result.append(metrics)
    return result

def visit(raw):
    home,guest=raw['home'],raw['guest']
    assert sorted(home)==sorted(guest)==raw['restored']==list(range(4)) and home!=guest
    scores={}
    for mode,events in raw['modes'].items():
        pred=[home.index(i) for i in range(4)]
        rejected=[set() for _ in pred]
        bits=0
        assert len(events)==36
        for n,(kind,i,m,y,f) in enumerate(events):
            expected='return' if n>=32 else 'train' if n%8<4 else 'test'
            assert expected==kind and i==(raw['orders'][n//8][n%8] if kind=='train' else n%4)
            assert m==(home if kind=='return' else guest)[i] and y==pred[m]
            if kind=='train':
                assert f==[int(i==y)]+({'supervised':[i],'paired':[home[i]]}.get(mode,[]))
                bits+=5+2*(len(f)-1)
                if mode=='strict' and y!=i:
                    rejected[m].add(y)
                    pred[m]=min(set(range(4))-rejected[m])
                if mode in ('supervised','paired'):pred[m]=i
            else:assert not f
        def acc(n):return sum(i==y for _,i,m,y,f in events[n:n+4])/4
        curve=[acc(n) for n in range(4,32,8)]
        scores[mode]=dict(curve=curve,perfect=curve.index(1)+1 if 1 in curve else None,
                          bits=bits,home=acc(32),drift=1-acc(32),restored=1)
    return scores

def check(g,s,raw,streams):
    if g==0:return [stream(d,i) for i,d in enumerate(raw)]
    if g==3:return pairs(raw)
    if g==4:return visit(raw)
    return dictionaries(g,s,raw,streams[int(g==5)])
