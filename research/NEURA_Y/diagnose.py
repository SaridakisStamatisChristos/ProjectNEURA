import numpy as np
from culture_score import greedy
# Privileged pixel-to-action classifier trained by squared loss on identity data.
x=np.eye(4,dtype='f')
w=np.linalg.lstsq(x,x,rcond=None)[0]
assert np.array_equal((x@w).argmax(1),np.arange(4))
# Privileged packet protocol, then rotate the listener mapping.
A=np.tile(x,(1,3))
B=A.T
for width in (2,3,4):
    code,ok=greedy(A,B,width)
    assert len(set(code))==width and ok.all()
    assert not greedy(A,np.roll(B,1,axis=1),width)[1].any()
print('PASS privileged perception and engineered signaling 4/4, rotated mapping 0/4')
