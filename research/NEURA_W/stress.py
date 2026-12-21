"""Exploratory full 40-option task. No adaptation."""
from lock import *
def stress(s):
    rule=json.loads(Path('locks.json').read_text())[str(s)]['rule']
    t=np.tile(split(s)[1],64)
    r=np.random.default_rng([s,99])
    a=r.permuted(np.tile(split(s)[1],(len(t),1)),axis=1)
    out={'t':t,'a':a}
    row={}
    for arm in ['ordered','bag']:
        m,choose=base(s,arm,t,a,r,1)
        p=choose(m)
        correct=a[np.arange(len(t)),p]==t
        row[arm]=float(correct.mean())
        out[arm]=p
        if arm=='ordered':
            ed=edit(m,rule)
            q=choose(ed)
            out['edited']=q
            row['joint']=float(np.mean(correct&(ed!=m).any(1)&(a[np.arange(len(t)),q]==REV[t])))
    save(root/f'{s}-stress.npz',out)
    return row
if __name__=='__main__':
    rows={s:stress(s) for s in CONFIRM}
    record(Path('stress.json'),rows)
    print({k:np.mean([r[k] for r in rows.values()]).item() for k in rows[15101]})
