from learn import *
def controls():
    bank=seal()
    for y in range(5):
        for x in range(5):
            for light in [86,118]:
                a=np.zeros((64,12,12),'u1')
                a[:,y:y+8,x:x+8]=T*light
                assert np.array_equal(features(a),bank)
    r=np.random.default_rng(864)
    ids=np.tile(np.arange(64),64)
    decoder={v.tobytes():np.unravel_index(i,(4,4,4)) for i,v in enumerate(bank)}
    msg=np.array([decoder[v.tobytes()] for v in features(render(ids,r))])
    tray=trays(ids,r)[:,:32].copy()
    tray[tray==ids[:,None]]=255
    for i,row in enumerate(tray):
        if 255 in row:row[row==255]=ids[i]
        else:row[0]=ids[i]
    tray=r.permuted(tray,axis=1)
    ix=msg@[16,4,1]
    assert np.array_equal(ix,ids)
    assert np.all((tray==ix[:,None]).sum(1)==1)
    for sub,goal in zip(np.split(tray,32),np.split(msg,32)):
        seen=features(render(sub,r))
        codes=np.array([decoder[v.tobytes()] for v in seen]).reshape(128,32,3)
        choice=(codes==goal[:,None]).all(2).argmax(1)
        assert np.array_equal(sub[np.arange(128),choice],goal@[16,4,1])
    t,a=next(stream(14501,100))
    m=r.integers(4,size=(100,3),dtype='u1')
    reward=r.integers(2,size=100).astype('f')
    for role in ['sender','receiver']:
        p=Whole(role,335)
        p.bank=bank
        def forward():
            if role=='sender':return p.emit(bank[t],False)@[16,4,1]
            return p.select(a,m,False)
        target=forward()
        grad=p.gradient(reward)
        def objective():
            forward()
            z=p.logits.astype(float)
            return np.mean(reward*(z[np.arange(100),target]-np.log(np.exp(z).sum(1))))
        for name,w in p.w.items():
            for j in np.argsort(abs(grad[name]).ravel())[-10:]:
                v=w.flat[j]
                w.flat[j]=v+.002
                hi=objective()
                w.flat[j]=v-.002
                lo=objective()
                w.flat[j]=v
                assert abs((hi-lo)/.004-grad[name].flat[j])<2e-5
    print('PASS 3200 views, 4096 lookup trials, 40 derivatives')
if __name__=='__main__':controls()
