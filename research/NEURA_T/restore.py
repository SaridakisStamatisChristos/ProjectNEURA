import hashlib, json, zipfile, sys
from pathlib import Path
assert __debug__
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
raw,root=map(Path,sys.argv[1:])
items=json.load(open('inventory.json'))
assert len(set(i['id'] for i in items))==len(items)==45
for i in items:
    p=raw/(str(i['id'])+'.zip')
    assert p.stat().st_size==i['size_in_bytes'] and 'sha256:'+sha(p)==i['digest']
    with zipfile.ZipFile(p) as z:assert z.testzip() is None
print(len(items),sum(i['size_in_bytes'] for i in items),'bytes passed size, digest and CRC')
for c in ['O_PLUS','P','Q','R','S']:
    folder=root/('NEURA_'+c)
    entries=(folder/'SHA256SUMS').read_text().splitlines()
    for line in entries:
        digest,name=line.split(maxsplit=1)
        assert sha(folder/name)==digest,name
    print(c,len(entries),'entries passed')
