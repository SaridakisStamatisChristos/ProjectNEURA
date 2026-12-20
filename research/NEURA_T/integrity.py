import json, hashlib, subprocess
from pathlib import Path
assert __debug__
graph=json.loads(Path('graph.json').read_bytes())
assert hashlib.sha256(Path('graph.json').read_bytes()).hexdigest()==Path('graph.sha256').read_text().strip()
for path,e in json.loads(Path('runtimes.json').read_text()).items():
    ref=e['ref']
    raw=subprocess.check_output(['git','-C','../..','show',ref+':'+path])
    assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==graph['source_blobs'][ref][path]
    lines=raw.decode().splitlines()
    assert all(v in [s.strip() for s in lines] for v in e['lines'])
for i in graph['raw']:
    x=next(x for x in graph['claims'] if i['id'] in x['raw_ids'])
    assert x['gate_id']==i['gate']
    subprocess.run(['git','-C','../..','merge-base','--is-ancestor',i['source_commit'],graph['snapshot']],check=True)
print('Workflow references and artifact ancestry passed')
