"""Evaluator side only. Never import in the policy worker."""
import hashlib
import numpy as np

def split(seed):
    r=np.random.default_rng([seed,0])
    a,b=r.permutation(8),r.permutation(8)
    d=((a[:,None]-b)%8).flatten()
    return tuple(np.flatnonzero(mask) for mask in (d>=3,d==2,d<2))

def commitment(parts):
    return hashlib.sha256(np.concatenate(parts).astype('u1').tobytes()).hexdigest()
