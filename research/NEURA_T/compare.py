"""After freezing the new implementation, compare with original S observers."""
import json, multiprocessing as mp, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path('../NEURA_S').resolve()))
from game import run,isolated
from verify import check

def main():
    assert __debug__
    context=mp.get_context('spawn')
    a,b=context.Pipe()
    worker=context.Process(target=isolated,args=(b,))
    worker.start()
    b.close()
    count=0
    try:
        for phase in ('pilot','confirm'):
            for seed,cells in json.loads(Path(phase+'.json').read_text())['correct'].items():
                raw=run(int(seed),a)
                scores=check(raw,int(seed))
                def counts(d):
                    return [[int(256*d[k][i,j]) for k in ('identity','A8','P8')] for i in range(5) for j in range(5) if i!=j]
                assert counts(scores)==cells,seed
                for i in range(10):raw['test'+str(i)][:]=0
                # Fitting and observer scoring are separate. Refit with spoiled evaluation inputs.
                from game import fit
                for i in range(5):
                    for j in range(5):
                        for mode in 'AP':
                            key=f'{i}_{j}_{mode}'
                            ids=raw[key][:8]
                            assert np.array_equal(fit(raw[f'anchor{i}'][ids],raw[f'home{j}'][ids]),raw[key+'8'])
                count+=len(cells)
    finally:
        a.send_bytes(b'')
        worker.join(10)
        if worker.is_alive():worker.terminate()
        assert worker.exitcode==0
    print(count,'ordered cells,',3*count,'exact counts matched. Anchor refits passed.')
if __name__=='__main__':main()
