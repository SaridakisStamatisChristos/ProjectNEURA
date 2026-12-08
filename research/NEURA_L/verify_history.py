import zipfile,io,hashlib,pathlib,json,sys
p=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path(__file__).parent.parent/'NEURA_Research_Package_v1.2.zip';b=p.read_bytes(); report=[]
for v,root in [('1.2','NEURA_K'),('1.1','NEURA_J'),('1.0','NEURA_v1.0')]:
 with zipfile.ZipFile(io.BytesIO(b)) as z:
  assert z.testzip() is None
  names=z.namelist();m=[x for x in names if x.endswith('/SHA256SUMS') or x=='SHA256SUMS'];assert len(m)==1
  mn=m[0];pref=mn.rsplit('/',1)[0]+'/' if '/' in mn else '';count=0
  for l in z.read(mn).decode().splitlines():
   if not l.strip():continue
   h,f=l.split(maxsplit=1);f=f.lstrip('*').removeprefix('./');assert hashlib.sha256(z.read(pref+f)).hexdigest()==h,(v,f);count+=1
  report.append(dict(version=v,files=len(names),manifest=count,archive_sha256=hashlib.sha256(b).hexdigest()))
  if v!='1.0':b=z.read(f'history/NEURA_Research_Package_v{float(v)-.1:.1f}.zip')
print(json.dumps(report,indent=2));assert [x['manifest'] for x in report]==[114,108,557]
