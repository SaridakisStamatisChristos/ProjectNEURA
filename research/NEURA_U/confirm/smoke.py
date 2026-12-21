from measure import *
seal()
bank=train.check()
for stage in (50,200):
    w={}
    for role in ('sender','receiver'):
        obj=Policy(role,stage,'3')
        w.update({role+'_'+k:v for k,v in obj.w.items()})
    out=decisions(998,w,*views(998,np.arange(4)))
    assert np.array_equal(out['base'],out['lighting'])
    assert len(out)==6
print('PASS synthetic V4 scoring')
