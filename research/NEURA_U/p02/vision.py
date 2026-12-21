import ctypes as c
from pathlib import Path
import numpy as np

def aligned(images):
    a=np.ascontiguousarray(images,dtype='u1').reshape(-1,144)
    out=np.zeros((len(a),72),'f')
    if not hasattr(aligned,'fn'):
        f=c.CDLL(str(Path(__file__).with_name('align.so').resolve())).align
        f.argtypes=[c.c_void_p,c.c_void_p,c.c_size_t]
        f.restype=c.c_int
        aligned.fn=f
    if aligned.fn(a.ctypes.data,out.ctypes.data,len(a)):raise ValueError('geometry')
    return out

def reference(images):
    x=images.reshape(-1,12,12)
    used=x.any(2)
    top=used.argmax(1)
    h=used.sum(1)
    out=np.zeros((len(x),8,8),'f')
    for height in np.unique(h):
        rows=np.flatnonzero(h==height)
        for start in [0,height//2]:
            b=x[rows[:,None],top[rows,None]+start+np.arange(height//2)]
            left=b.any(1).argmax(1)
            pixels=np.take_along_axis(b,(left[:,None,None]+np.arange(8))%12,axis=2)
            out[rows,start:start+height//2]=np.where(pixels>0,np.where(pixels>174,1,-1),0)
    return np.column_stack((out.reshape(-1,64),abs(out).mean(2)))
