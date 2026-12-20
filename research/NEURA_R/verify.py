"""Independent integer-string decoder, reference receiver and metrics."""
import numpy as np
from collections import Counter
import math

def slots(buf,k):
    assert buf.dtype==np.uint8
    stream=''.join(format(int(x),'08b') for x in buf)
    assert len(stream)%(2*k)==0
    return np.array([int(stream[i:i+2],2) for i in range(0,len(stream),2)]).reshape(-1,k)

def features(d,m,wide=False,drop=''):
    cols=[np.ones(len(d))]
    for j,col in enumerate(d.T):
        cat=bool(int(m)&(1<<j))
        scale=int(drop!=('C' if cat else 'L'))
        if wide or cat:cols.extend([scale*(col==i) for i in range(4)])
        else:cols.append(scale*(col-1.5))
    return np.column_stack(cols)

def read(r,key,k,domain='O',wide=False):
    m=int(r[key+'_mask'])
    d=slots(r[key+'_wire'],k)
    out=[]
    for j in range(k):
        field='fixed' if m<0 else 'cat' if m&(1<<j) else 'latent'
        col=r[domain+'_'+field][:,j]
        if key.startswith('sub') and key[-1]==('C' if field=='cat' else 'L'):col=(col+1)%4
        out.append(col)
    assert np.array_equal(d,np.column_stack(out))
    return features(d,m,wide)

def metrics(y,p):
    c=p[:,6].clip(0,1)
    bins=np.minimum(9,(c*10).astype(int))
    ece=sum(abs((c-y[:,6])[bins==i].sum()) for i in range(10))/len(y)
    return dict(mse=float(np.mean((p[:,:6]-y[:,:6])**2)),
        acc=float(np.mean((c>=.5)==y[:,6])),brier=float(np.mean((c-y[:,6])**2)),ece=float(ece))

def check1(r):
    y=r['target']
    assert y.shape==(512,7)
    result={}
    for k in (2,4,6,8):
        for arm in ('cat','latent','hybrid','fixed','analog'):
            key=f'b{k}_{arm}'
            z=np.column_stack([np.ones(512),r['O_float'][:,:k]]) if arm=='analog' else read(r,key,k)
            w=r[key+'_w']
            assert np.allclose(z[:128].T@(z[:128]@w-y[:128])+.1*w,0,atol=1e-8)
            row=metrics(y[256:384],z[256:384]@w)
            row.update(params=w.size,shift=metrics(y[384:],z[384:]@w)['mse'])
            if arm!='analog':
                d=slots(r[key+'_wire'],k)[256:384]
                counts=Counter(map(tuple,d))
                row['entropy']=sum(n/128*math.log2(128/n) for n in counts.values())
                row['bits']=2*k
            result[key]=row
        result[f'clip{k}']=float(np.mean(abs(r['O_float'][256:384,:k])>=2))
    result['silent']=metrics(y[256:384],np.tile(r['silence'],(128,1)))
    return result

def check2(r):
    y=r['target']
    dev=[]
    for j in range(1,15):
        key='alloc'+str(j)
        z=read(r,key,4)
        dev.append(metrics(y[128:256],z[128:256]@r[key+'_w'])['mse'])
    assert np.allclose(dev,r['selection'],atol=1e-12,rtol=0)
    m=int(r['chosen'])
    assert m==dev.index(min(dev))+1
    key='alloc'+str(m)
    w=r[key+'_w']
    sl=slice(256,384)
    d=slots(r[key+'_wire'],4)
    def score(z,weight=w):return metrics(y[sl],z[sl]@weight)['mse']
    row=dict(joint=score(features(d,m)),cat_bits=2*m.bit_count())
    for arm in ('C','L'):
        z=features(d,m,drop=arm)
        row['drop'+arm]=score(z)
        row['sub'+arm]=score(read(r,'sub'+arm,4))
        v=r['drop'+arm+'_w']
        assert np.allclose(z[:128].T@(z[:128]@v-y[:128])+.1*v,0,atol=1e-8)
        row['retrain'+arm]=score(z,v)
    return row

def check3(r):
    y=r['target']
    words=np.arange(256)
    bits=np.array([bin(i).count('1') for i in words])
    payload=slots(r['b2_hybrid_wire'],2)@np.array([4,1])
    table=features(np.array([divmod(i,4) for i in range(16)]),1)@r['b2_hybrid_w']
    row={}
    for arm in ('learned','repeat','hamming','plain'):
        sent=r['sent_'+arm]
        assert len(sent)==512 and sent.dtype==np.uint8
        rec={}
        if arm!='plain':
            b=r['book_'+arm].astype(int)
            assert len(set(b))==16 and np.array_equal(b[payload],sent)
            distance=bits[b[:,None]^words]
            if arm=='hamming':assert np.min(bits[b[:,None]^b]+8*np.eye(16))==4
            for prob in (.04,.12):
                ch=prob**distance*(1-prob)**(8-distance)
                assert np.allclose(ch.sum(1),1)
                rec['oracle_acc'+str(prob)]=float(ch.max(0).sum()/16)
                px=ch[payload[:128]]
                centroid=(px.T@y[:128,:6])/px.sum(0)[:,None]
                rec['oracle_mse'+str(prob)]=float((px*((y[:128,None,:6]-centroid)**2).mean(2)).sum()/128)
                if arm=='learned' and prob==.04:
                    expected=(px*((y[:128,None,:6]-table[distance.argmin(0),:6])**2).mean(2)).sum()/128
                    assert abs(expected-min(r['loss']))<1e-10
        else:assert np.array_equal(sent,r['b4_hybrid_wire'])
        for name in ('clean','p04','p12','burst','erase'):
            e=r['noise_'+name]
            got=r['recv_'+arm+'_'+name]
            assert np.array_equal(got,sent&~e if name=='erase' else sent^e)
            if name in ('burst','erase'):assert set(e)<=set(3<<j for j in range(7))
            if name=='clean':assert not e.any()
            if arm=='plain':
                d=slots(got,4)
                z=features(d,3)
                if name=='erase':
                    for j in range(4):
                        bad=(e>>(6-2*j))&3!=0
                        if j<2:z[bad,1+4*j:5+4*j]=0
                        if j>=2:z[bad,9+j-2]=0
                p=z@r['b4_hybrid_w']
            else:
                obs=got.astype(int)[:,None]^b
                if name=='erase':obs&=(255-e[:,None])
                p=table[bits[obs].argmin(1)]
            assert np.array_equal(p,r['prediction_'+arm+'_'+name])
            rec[name]=metrics(y[256:384],p[256:384])['mse']
        row[arm]=rec
    return row

def check4(r):
    output={}
    for dom in ('N','O'):
        for arm in ('cat','latent','hybrid','fixed'):
            key=dom+arm
            m=int(r[key+'_mask'])
            read(r,key,4,dom)
            assert np.array_equal(r[key+'_noisy'],r[key+'_wire']^r[dom+'_noise'])
            for wide in (0,1):
                for noisy in (0,1):
                    d=slots(r[key+('_noisy' if noisy else '_wire')],4)
                    z=features(d,m,wide)[:,1:]
                    for n in ((32,128) if dom=='O' else (64,380)):
                        prefix=key+f'_{wide}_{n}'
                        row={}
                        if dom=='N':
                            target=r['N_target']
                            logits=(np.column_stack([np.ones(len(z)),z])@r[prefix]).reshape(len(z),109,3)
                            labels=logits.argmax(2)
                            for split in ('composition','shape','depth4','depth5'):
                                ix=r['N_split']==split
                                assert ix.sum()==80
                                ok=labels[ix]==target[ix]
                                row[split]=float(ok[:,:108].mean())
                                row[split+'_exact']=float(ok.all(1).mean())
                                row[split+'_type']=float(ok[:,108].mean())
                        else:
                            q,bias,scale=[r['O_'+i] for i in ('q','bias','scale')]
                            h=np.column_stack([np.ones(len(z)),bias,q,z,z*q[:,None]])
                            prod=np.column_stack([z[:,i]*z[:,j] for i in range(z.shape[1]) for j in range(i,z.shape[1])])
                            u=np.column_stack([np.ones(len(z)),scale,z,prod,prod*scale[:,None]])
                            hit=(h@r[prefix+'class']>0)==(r['O_yclass']>0)
                            err=(u@r[prefix+'energy']-r['O_yenergy'])**2
                            for name,sl in [('test',slice(256,384)),('shift',slice(384,512))]:
                                row[name]=float(hit[sl].mean())
                                row[name+'_energy']=float(err[sl].mean())
                        output[prefix+'_'+str(noisy)]=row
    return output
