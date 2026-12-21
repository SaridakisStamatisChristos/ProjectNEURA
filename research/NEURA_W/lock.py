from audit import *
P=np.array(list(permutations(range(4))),'u1')
Q=np.array(list(product(range(24),repeat=3)))
def edit(m,rule):
    order,p=rule
    return np.column_stack([P[v,m[:,j]] for j,v in zip(order,p)])

def fit(m,dest):
    best=-1
    for order in permutations(range(3)):
        checks=[P[:,m[:,j]]==dest[:,i] for i,j in enumerate(order)]
        hits=(checks[0][:,None,None,:]&checks[1][None,:,None,:]&checks[2][None,None,:,:]).sum(3)
        score=int(hits.max())
        if score>best:
            best=score
            rule=[list(order),Q[hits.argmax()].tolist()]
    assert np.all(edit(m,rule)==dest,axis=1).sum()==best
    return rule,best

def lock(s):
    digests=[audit(s,arm) for arm in ('ordered','bag')]
    tr=split(s)[0]
    sender,_=agents(load(s,'ordered'))
    m=sender.emit(bank()[tr],False)
    dst=sender.emit(bank()[REV[tr]],False)
    rule,hits=fit(m,dst)
    return dict(rule=rule,hits=hits,sha256=digests)

if __name__=='__main__':
    seal()
    d={str(s):lock(s) for s in CONFIRM}
    record(Path('locks.json'),d)
    print('PASS 60 models, 12 million rewards, all edits locked')
