"""Run from research/NEURA_T with full git history. Hash git bytes, not autocrlf."""
from pathlib import Path
import subprocess, hashlib, json
from functools import lru_cache
assert __debug__
base='d6fe40e7dbac4086ac559a33dd1ba31aa0e77285'
def git(*args):
    return subprocess.check_output(['git','-C','../..',*args])
@lru_cache(None)
def read(path):
    return git('show',base+':'+path)
def digest(path):return hashlib.sha256(read(path)).hexdigest()
@lru_cache(None)
def scripts(ref,dir):
    git('merge-base','--is-ancestor',ref,base)
    ls=git('ls-tree','-r',ref,'research/'+dir,'.github/workflows').decode().splitlines()
    return {p:meta.split()[2] for line in ls for meta,p in [line.split('\t')] if p.endswith(('.py','.sh','.yml')) and (p.startswith('research/') or dir.lower().replace('_','-') in p.lower())}
archive=json.loads(read('research/ARCHIVE_INDEX.json'))['archives']
ledger=json.loads(read('research/NEURA_M/evidence_ledger.json'))['gates'][:42]
cp=json.loads(read('research/NEURA_M/checkpoint.json'))
raw=json.loads(Path('inventory.json').read_text())
assert len(cp['gates'])==42 and sum(a['manifest_entries'] for a in archive)==869
history={}
hashes={}
for a in archive:
    for f in a['imported']:
        p=f['path']
        assert len(read(p))==f['bytes'] and digest(p)==f['sha256'],p
        hashes[p]=digest(p)
    report=next(f['path'] for f in a['imported'] if f['path'].endswith(('RESEARCH_REPORT.md','/REPORT.md')))
    for letter in ('ABCDEFGHI' if a['version']=='1.0' else a['root'][-1]):
        lines=read(report).decode().splitlines()
        refs=[s for s in lines if s.startswith('| '+letter+' |')] if letter<'J' else [s for s in lines if s.startswith('#')]
        assert refs
        history[letter]=dict(report=report,scope=refs,root=a['root'],archive=a['archive_sha256'],classification='historical retrospective')
assert len(hashes)==200 and len(history)==12
sources={}
for i,x in enumerate(ledger):
    k=x['gate_id']
    assert k=='MNOPQRS'[i//6]+str(i%6) and x['execution_status']=='VERIFIED'
    assert cp['gates'][i]['gate']==k
    ref=x['source_commit']
    if ref not in sources:sources[ref]=scripts(ref,'NEURA_'+k[0])
    assert sources[ref],k
    x['classification']='recorded primary, diagnostics excluded'
    x['files']=sorted(set(x['evidence']+x['preregistration_ref'].split('; ')+[v for v in x['verification'] if v.startswith('research/')]))
    for p in x['files']:hashes[p]=digest(p)
    x['raw_ids']=[r['id'] for r in raw if r['run_id'] in x['run_ids']]
    x['runtime_fields']={}
    def collect(d):
        if isinstance(d,dict):
            for key,v in d.items():
                if key.lower() in ('python','numpy','platform','torch','python_version','numpy_version') and isinstance(v,str):
                    x['runtime_fields'][key]=v
                elif isinstance(v,dict):collect(v)
    for p in x['files']:
        if p.endswith('.json'):collect(json.loads(read(p)))
    if k[0] in 'PQRS':x['runtime_fields'].update(python='3.12',numpy='2.3.5')
for p in ['research/NEURA_O_PLUS/REPORT.md','research/NEURA_O_PLUS/PROTOCOL.md','research/NEURA_O_PLUS/results/tests.json']:
    hashes[p]=digest(p)
assert set(r['id'] for r in raw)==set(n for x in ledger for n in x['raw_ids'])
out=dict(snapshot=base,historical=history,claims=ledger,files=hashes,source_blobs=sources,supplement=cp['supplement'],
         backups={k:v for k,v in cp.items() if k.startswith('campaign_')},raw=raw)
data=json.dumps(out,sort_keys=True,ensure_ascii=True,separators=(',',':'))+'\n'
Path('graph.json').write_bytes(data.encode())
print(len(hashes),len(sources),len(ledger),hashlib.sha256(data.encode()).hexdigest())
if Path('graph.sha256').exists():assert hashlib.sha256(data.encode()).hexdigest()==Path('graph.sha256').read_text().strip()
