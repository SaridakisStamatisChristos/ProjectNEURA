import sys,json,hashlib
from pathlib import Path
import numpy as np
from codec import *
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'NEURA_O'))
import o4_transfer as o

def physical(s):
    v=[o.world(s,'train'),o.world(s+10000,'train'),o.world(s,'test'),o.world(s,'shift')]
    a={k:np.concatenate([w[k] for w in v]) for k in v[0]}
    assert len(np.unique(a['x'],axis=0))==512
    return a

def language(path):
    buf=Path(path).read_bytes()
    assert hashlib.sha256(buf).hexdigest()=='6ffb4501249ab66d9d2f2ae7e99a58da7c54f81cec3d5114e22db258b342e276'
    rows=json.loads(buf)['records']
    assert len(set(r['semantic_sha256'] for r in rows))==len(rows)
    vocab=sorted(set(t for r in rows if r['split']=='train' for t in r['observation']))
    x=np.array([[r['observation'].count(t) for t in vocab]+[int(r['observation'][0]==t) for t in vocab] for r in rows],float)
    y=np.array([list(bytes.fromhex(r['denotation']))+[int(r['type']=='I')] for r in rows])
    return x,y,np.array([r['split'] for r in rows])

def transmit(raw,key,d,mask,wide=False):
    wire=pack(d)
    raw[key+'_wire']=wire
    raw[key+'_mask']=mask
    return feat(unpack(wire,d.shape[1]),mask,wide)

def base(s,a,raw):
    x=a['x']
    y=np.c_[x,a['f'][:,2]>0]
    b=bank(x,128,s)
    raw.update({'O_'+k:v for k,v in b.items()})
    raw['target']=y
    for k in (2,4,6,8):
        for arm,m in arms(k).items():
            key=f'b{k}_{arm}'
            z=transmit(raw,key,digits(b,k,m),m)
            raw[key+'_w']=ridge(z[:128],y[:128])
        raw[f'b{k}_analog_w']=ridge(np.c_[np.ones(128),b['float'][:128,:k]],y[:128])
    raw['silence']=y[:128].mean(0)
    return b

def specialize(b,raw):
    y=raw['target']
    losses=[]
    for m in range(1,15):
        key='alloc'+str(m)
        z=transmit(raw,key,digits(b,4,m),m)
        w=ridge(z[:128],y[:128])
        raw[key+'_w']=w
        losses.append(np.mean((z[128:256]@w[:,:6]-y[128:256,:6])**2))
    m=int(np.argmin(losses))+1
    raw.update(selection=np.array(losses),chosen=m)
    d=digits(b,4,m)
    for role,idx in [('C',((m>>np.arange(4))&1)>0),('L',((m>>np.arange(4))&1)==0)]:
        u=d.copy()
        u[:,idx]=(u[:,idx]+1)%4
        transmit(raw,'sub'+role,u,m)
        z=feat(d,m)
        drop=np.repeat(idx,[4 if m>>j&1 else 1 for j in range(4)])
        z[:,1:][:,drop]=0
        raw['drop'+role+'_w']=ridge(z[:128],y[:128])

def robust(s,raw):
    v=raw['b2_hybrid_wire']
    payload=(np.column_stack([v>>4,v&15])).ravel()
    pred=feat(np.array(list(np.ndindex(4,4))),1)@raw['b2_hybrid_w'][:,:6]
    cb,loss=books(s,payload[:128],raw['target'][:128,:6],pred)
    raw['loss']=loss
    for name,book in cb.items():
        raw['book_'+name]=book
        raw['sent_'+name]=book[payload].astype('uint8')
    raw['sent_plain']=raw['b4_hybrid_wire']
    for name,e in errors(s,512).items():
        raw['noise_'+name]=e
        for arm in [*cb,'plain']:
            wire=raw['sent_'+arm]
            raw['recv_'+arm+'_'+name]=wire&~e if name=='erase' else wire^e

def transfer(s,a,b,nset,raw):
    x,y,split=nset
    train=np.flatnonzero(split=='train')
    assert len(train)==380
    nb=bank(x,380,s) if np.array_equal(train,np.arange(380)) else bank(x[np.r_[train,np.flatnonzero(split!='train')]],380,s)
    order=np.r_[train,np.flatnonzero(split!='train')]
    raw.update({'N_'+k:v for k,v in nb.items()})
    raw.update(N_order=order,N_target=y[order],N_split=split[order],N_X=x[order])
    for key in ('q','bias','scale','yclass','yenergy'):raw['O_'+key]=a[key]
    for domain,src,n in [('O',b,512),('N',nb,len(y))]:
        noise=errors(s,n)['p04']
        raw[domain+'_noise']=noise
        for arm,m in arms(4).items():
            key=domain+arm
            transmit(raw,key,digits(src,4,m),m)
            raw[key+'_noisy']=raw[key+'_wire']^noise
            for wide in (0,1):
                z=feat(unpack(raw[key+'_wire'],4),m,wide)[:,1:]
                for budget in ((32,128) if domain=='O' else (64,380)):
                    prefix=key+f'_{wide}_{budget}'
                    if domain=='O':
                        for task in ('class','energy'):
                            X=o.design(a,z,task)
                            raw[prefix+task]=ridge(X[:budget],a['y'+task][:budget])
                    else:
                        target=np.eye(3)[raw['N_target'][:budget]].reshape(budget,-1)
                        raw[prefix]=ridge(np.c_[np.ones(budget),z[:budget]],target)

def receive(r):
    # Erased slots are neutralized for the plain arm. Unknown bits omitted for codes.
    for arm in ('plain','learned','repeat','hamming'):
        for name in ('clean','p04','p12','burst','erase'):
            buf=r['recv_'+arm+'_'+name]
            if arm=='plain':
                z=feat(unpack(buf,4),3)
                if name=='erase':
                    for j,cols in enumerate((slice(1,5),slice(5,9),9,10)):
                        z[unpack(r['noise_erase'],4)[:,j]!=0,cols]=0
                p=z@r['b4_hybrid_w']
            else:
                book=r['book_'+arm]
                if name=='erase':
                    payload=np.zeros(len(buf),int)
                    for e in np.unique(r['noise_erase']):
                        idx=r['noise_erase']==e
                        payload[idx]=decode(book,int(e))[buf[idx]]
                else:payload=decode(book)[buf]
                p=feat(np.c_[payload//4,payload%4],1)@r['b2_hybrid_w']
            r['prediction_'+arm+'_'+name]=p
