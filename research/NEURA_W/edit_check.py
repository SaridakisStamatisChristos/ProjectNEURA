"""Enumerate substitution rules via integer bit sets, using alternate sender."""
from audit import *
def verify(s):
    tr=split(s)[0]
    w=load(s,'ordered')
    m=send(w,bank()[tr],'3')
    dest=send(w,bank()[REV[tr]],'3')
    perms=list(permutations(range(4)))
    hits={}
    for i,j in product(range(3),repeat=2):
        hits[i,j]=[sum(1<<l for l,(a,b) in enumerate(zip(m[:,i],dest[:,j])) if p[a]==b) for p in perms]
    best=-1
    for x,y,z in permutations(range(3)):
        for i,a in enumerate(hits[x,0]):
            for j,b in enumerate(hits[y,1]):
                for k,c in enumerate(hits[z,2]):
                    n=(a&b&c).bit_count()
                    if n>best:
                        best=n
                        rule=[[x,y,z],[i,j,k]]
    lock=json.loads(Path('locks.json').read_text())[str(s)]
    assert rule==lock['rule'] and best==lock['hits']
if __name__=='__main__':
    for s in CONFIRM:verify(s)
    print('PASS 2488320 reversal rule checks')
