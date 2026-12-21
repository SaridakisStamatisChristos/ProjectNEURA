"""Exploratory upper bound for any sender using each fixed primary receiver."""
from itertools import product
from verify import check,parts,np
from pathlib import Path
import json,sys

def analyze(root):
    bank=check()
    packets=np.array(list(product(range(4),repeat=3)))
    rows={}
    for s in range(14101,14131):
        tr,dev,test=parts(s)
        with np.load(root/f'{s}-3.npz') as w:
            x=np.tanh(bank@w['receiver_image'])
            h=np.zeros((64,32),'f')
            for tok in packets.T:
                h=np.tanh(h@w['receiver_rec']+w['receiver_token'][tok])
            score=h@x.T
            reach=(score==score.max(1,keepdims=True)).any(0)
        with np.load(root/f'{s}-eval.npz') as a:
            known=set(map(bytes,a['f_3msg']))
            reused=sum(bytes(z) in known for z in a['v_3msg'][:16])
            assert np.all(reach[a['v_tray'][np.arange(1024),a['v_3']]])
        rows[s]=[int(reach[tr].sum()),int(reach[dev].sum()),int(reach[test].sum()),reused]
    print('reachable familiar / development / test and reused test packets',np.sum(list(rows.values()),axis=0))
    (root/'reach.json').write_text(json.dumps(rows,indent=1)+'\n')
if __name__=='__main__':analyze(Path(sys.argv[1]))
