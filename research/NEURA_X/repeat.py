"""Re-run a complete matched confirmation pair and compare each logged array."""
from learn import *
import tempfile,learn
if __name__=='__main__':
    s=16101
    w={f:load(s,f) for f in FAMILIES}
    here=learn.ROOT
    with tempfile.TemporaryDirectory() as tmp:
        try:
            learn.ROOT=Path(tmp)
            for f in FAMILIES:
                fit(s,f)
                actual=load(s,f)
                assert set(w[f])==set(actual)
                for k,v in actual.items():assert np.array_equal(v,w[f][k]),(f,k)
                print('exact rerun',s,f,flush=True)
        finally:learn.ROOT=here
