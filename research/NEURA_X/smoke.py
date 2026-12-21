"""Synthetic fixture using separate random weights. No learned holdout scoring."""
from exchange import *
from tracecheck import verify
from tempfile import TemporaryDirectory
import os

if __name__=='__main__':
    s=16101
    with TemporaryDirectory() as tmp:
        here=os.getcwd()
        try:
            os.chdir(tmp)
            ROOT.mkdir()
            dummy={}
            for f in FAMILIES:
                w={}
                for j,role in enumerate(['sender','receiver']):
                    p=Policy(role,10+j,'3')
                    w.update({role+'_'+k:v for k,v in p.w.items()})
                file=ROOT/f'{s}-{f}.npz'
                np.savez(file,**w)
                dummy[f'{s}-{f}']={**fit(s,f),'sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
            dummy.update({str(i):None for i in range(58)})
            record('locks.json',dummy)
            assess(s)
            for f in FAMILIES:verify(s,f)
        finally:os.chdir(here)
    train.stream=draws
    out=train.train(16999,'3',np.resize(bank('boxes')[:12],(64,72)),1000)
    verify_log(out['log'],16999,1000)
    print('PASS synthetic transfer, packet editing, replay and variable trays')
