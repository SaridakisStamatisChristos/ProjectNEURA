import json,sys,statistics
from pathlib import Path
def average(seq):
    x=seq[0]
    if isinstance(x,dict):return {k:average([r[k] for r in seq]) for k in x}
    if isinstance(x,list):return [average([r[i] for r in seq]) for i in range(len(x))]
    if x is None:return None
    return round(statistics.mean(seq),7)
def summarize(out):
    data=json.loads((out/'scores.json').read_text())
    result={}
    for g,rows in data.items():
        m=[v['metrics'] for v in rows.values() if v['phase']=='confirm']
        if g=='4':
            for row in m:
                for r in row.values():
                    r['success']=int(r['perfect'] is not None)
                    if not r['success']:r['perfect']=5
        result[g]=average(m)
    (out/'means.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':summarize(Path(sys.argv[1]))
