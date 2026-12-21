from lock import *

def evaluate(s):
    locks=json.loads(Path('locks.json').read_text())
    assert set(locks)==set(map(str,CONFIRM))
    rule=locks[str(s)]['rule']
    for k,h in zip(('ordered','bag'),locks[str(s)]['sha256']):
        assert hashlib.sha256((root/f'{s}-{k}.npz').read_bytes()).hexdigest()==h
    out={}
    familiar(s,out)
    ids=split(s)[1]
    t,a=trials(s,ids,2560,'square',12)
    m,choose=base(s,'ordered',t,a,np.random.default_rng([s,12,1]))
    bag,predict=base(s,'bag',t,a,np.random.default_rng([s,12,1]))
    out.update(t=t,a=a,m=m,p=choose(m),bm=bag,bp=predict(bag))
    ed=edit(m,rule)
    r=np.random.default_rng([s,15])
    mask=r.random(m.shape).argsort(1)<(ed!=m).sum(1)[:,None]
    noise=((m+r.integers(1,4,m.shape)*mask)%4).astype('u1')
    video=render(t,False)[:,::-1]
    sender,_=agents(load(s,'ordered'))
    film=sender.emit(pixels(video),False)
    assert np.array_equal(film,send(load(s,'ordered'),bank()[REV[t]],'3'))
    for k,q in [('edit',ed),('random',noise),('back',m[:,::-1]),('video',film),
                ('shuffle',np.random.default_rng([s,14]).permutation(m))]:
        out[k+'m']=q
        out[k+'p']=choose(q)
    # Blind pair scoring. Every ordered pair appears equally often in both positions.
    r=np.random.default_rng([s,13])
    u=np.tile(ids,64)
    order=r.permutation(len(u))
    a2=np.column_stack([u,REV[u]])
    a2[len(u)//2:]=a2[len(u)//2:,::-1]
    u,a2=u[order],a2[order]
    m2,c2=base(s,'ordered',u,a2,r,1)
    out.update(u=u,a2=a2,m2=m2,p2=c2(m2),sh2=c2(r.permutation(m2)))
    save(root/f'{s}-eval.npz',out)
    print(s,'verified',flush=True)

if __name__=='__main__':
    for s in map(int,sys.argv[1:]):
        assert s in CONFIRM
        evaluate(s)
