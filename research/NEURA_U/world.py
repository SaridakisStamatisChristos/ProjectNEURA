import numpy as np

def templates():
    y,x=np.mgrid[-4:4,-4:4]*2+1
    masks=[x*x+y*y<=64,abs(x)+abs(y)<=8,abs(x)<=3,abs(y)<=3,
           np.minimum(abs(x),abs(y))<=3,np.abs(x-y)<=4,
           np.abs(x+y)<=4,np.maximum(abs(x),abs(y))>=5]
    row,col=np.indices((8,8))
    patterns=[col%2,row%2,(col+row)%2,col//2%2,row//2%2,
              (col+row)//2%2,(col-row)//2%2,(row//2+col//2)%2]
    return np.array([m*(140+90*p) for m in masks for p in patterns],dtype='u1')

T=templates()
def render(ids,rng):
    # Small horizontal shear in either direction, translation and lighting.
    n=ids.size
    out=np.zeros((n,12,12),dtype='u1')
    dy,dx=rng.integers(1,4,(2,n))
    shear=rng.integers(-1,2,n)
    idx=np.arange(n)
    block=T[ids.reshape(-1)]
    for j in range(8):
        out[idx[:,None],(dy+j)[:,None],(dx+shear*((j>=4)*2-1))[:,None]+np.arange(8)]=block[:,j]
    out=(out*rng.uniform(.85,1.08,(n,1,1)).astype('f')).astype('u1')
    return out.reshape(*ids.shape,12,12)

def packet(p,n):
    if not isinstance(p,np.ndarray) or p.shape!=(n,3) or p.dtype!=np.uint8 or (p>3).any():
        raise ValueError('invalid packet')
    return np.frombuffer(p.tobytes(),dtype='u1').reshape(n,3)

def score(tray,target,action):
    if action.dtype.kind not in 'iu' or action.shape!=target.shape or (action>=64).any() or (action<0).any():
        raise ValueError('invalid action')
    return (tray[np.arange(len(target)),action]==target).astype('f')

def observe(role,fields,n):
    expected={'sender':{'image':(n,12,12)},'receiver':{'tray':(n,64,12,12),'wire':(n,3)}}[role]
    if fields.keys()!=expected.keys():raise ValueError('private field')
    for k,shape in expected.items():
        if fields[k].shape!=shape or fields[k].dtype!=np.uint8:raise ValueError(k)
    if role=='receiver':packet(fields['wire'],n)
    return fields
