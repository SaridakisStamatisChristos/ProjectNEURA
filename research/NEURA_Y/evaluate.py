from world import *
import sys

def audit(log,s,n,arm):
    x,q,_=stream(s,n)
    assert log.dtype==np.uint8 and log.shape==(n,6) and log.max()<4
    a,b,c,y,r,p=log.T
    assert np.array_equal(r,y==truth(x,q))
    assert np.array_equal(b,p if arm in ('talk','one') else np.zeros_like(p) if arm=='dummy' else np.r_[np.zeros(100),p[:-100]])

def score(s,n):
    x,q=grid()
    t=truth(x,q)
    i=np.arange(len(t))
    order=np.random.default_rng([s,31]).permutation(len(t))
    out={}
    d={'seed':s}
    for arm in ARMS:
        with np.load(ROOT/f'{s}-{arm}.npz') as f:w=dict(f)
        audit(w.pop('log'),s,n,arm)
        assert all(np.isfinite(v).all() for v in w.values())
        for mode in ['hidden','clear']:
            k=arm+'_'+mode
            A,B=views(x,q,np.full(len(t),mode=='clear'))
            def linear(X,name):
                m=w[name]
                z=X@m
                alt=m[np.nonzero(X)[1].reshape(len(X),-1)].sum(1)
                assert np.array_equal(z,alt)
                return z
            a=linear(A,'Aa').argmax(1)
            h=linear(A,'Ab')
            if arm=='one':
                b=h.argmax(1)
                c=linear(A,'Ac').argmax(1)
            else:
                b=(linear(B,'Bq')+w['Bfirst'][a]).argmax(1)
                if arm=='dummy':b.fill(0)
                if arm=='replay':b[order]=b[np.roll(order,1)]
                def answer(reply):
                    return h.reshape(-1,4,4)[i,reply].argmax(1)
                c=answer(b)
            z=linear(B,'Banswer').reshape(-1,12,4)
            bias=linear(B,'Bbias')
            def decide(end):
                y=(z[i[:,None],np.column_stack([a,4+b,8+end])].sum(1)+bias).argmax(1)
                alt=(z[i,a]+z[i,b+4]+z[i,end+8]+bias).argmax(1)
                assert np.array_equal(y,alt)
                return y
            y=decide(c)
            out[k]=np.column_stack([a,b,c,y]).astype('u1')
            d[k]=float(np.mean(y==t))
            if arm=='talk':
                wrong=[]
                for j in range(1,4):
                    bb=np.roll(b.reshape(-1,4),j,axis=1).ravel()
                    cc=answer(bb)
                    yy=decide(cc)
                    out[k+str(j)]=np.column_stack([bb,cc,yy]).astype('u1')
                    wrong.append(int((yy==t).sum()))
                d[mode+'_loss_count']=3*int((y==t).sum())-sum(wrong)
                d[mode+'_shuffle_loss']=d[k]-float((decide(c[order])==t).mean())
                if mode=='hidden':
                    all_b=(w['Bq'][:4,None,:]+w['Bfirst'][None,:,:]).argmax(2)
                    d['first_independent_rows']=int((np.ptp(all_b,axis=1)==0).sum())
                    d['reply_types']=len(np.unique(b))
    d['Y2']=d['talk_hidden']-max(.8125,*(d[a+'_hidden'] for a in ARMS[1:]))
    d['Y3']=(d['hidden_loss_count']-d['clear_loss_count'])/3072
    save(ROOT/f'{s}-eval.npz',**out)
    return d

if __name__=='__main__':
    pilot=sys.argv[1]=='pilot'
    rows=[score(s,50000 if pilot else 200000) for s in (PILOT if pilot else TEST)]
    record('pilot.json' if pilot else 'dialogue.json',rows)
    print({k:round(float(np.mean([r[k] for r in rows])),5) for k in rows[0]})
    if pilot:assert np.mean([r['talk_hidden'] for r in rows])>=.35 and sum(r['talk_hidden']>.25 for r in rows)>=4
