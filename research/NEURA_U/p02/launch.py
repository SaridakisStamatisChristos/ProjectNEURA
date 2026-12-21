import sys,json
from pathlib import Path
sys.path.insert(0,'.')
import pilot,policy,diagnose,audit
from vision import aligned,reference

# Resolve the pilot manifest without changing the historical files.
def local_path(p):
    return Path('p02/manifest.json' if p=='../NEURA_V/manifest.json' else p)
pilot.Path=diagnose.Path=audit.Path=local_path
if sys.argv[1]=='new':
    policy.features=diagnose.features=aligned
    audit.encode=lambda x,w: audit.np.tanh(reference(x)@w)
elif sys.argv[1]!='old':raise ValueError
if __name__=='__main__':
    arm=sys.argv[1]
    root=Path('p02')/arm
    root.mkdir(exist_ok=True)
    audit.run()
    audit.derivatives()
    for s in map(int,sys.argv[2:]):
        assert 14201<=s<=14205
        if not (root/f'{s}.npz').exists():pilot.execute(s,root)
        out=audit.audit(root,s)
        out['probe']=diagnose.probe(s)
        print(arm,s,out['correct'],out['probe'],flush=True)
        record=root/f'{s}.json'
        data=json.dumps(out,indent=2)+'\n'
        if record.exists():assert record.read_text()==data
        else:record.write_text(data)
