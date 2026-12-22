"""Generate or check a separate numerical reference without changing primary evidence."""
from matched import *
from crossover import cross
import os, tempfile, shutil
import measure
import subprocess

if __name__=='__main__':
    source=Path.cwd()
    kernel=os.environ['OPENBLAS_CORETYPE']
    assert kernel in ('Haswell','SkylakeX')
    with tempfile.TemporaryDirectory() as work:
        os.chdir(work)
        try:
            subprocess.run([sys.executable,str(source/'pilot.py')],check=True)
            subprocess.run([sys.executable,str(source/'measure.py')],check=True)
            subprocess.run([sys.executable,str(source/'audit.py')],check=True)
            s=PAIRS[0]
            run(s)
            sample=assess(s)
            alternate=cross(s)
            pilot=json.loads(Path('results.json').read_text())
            if kernel=='SkylakeX':
                for name,actual in [('results',pilot),('paired',sample),('crossover',alternate)]:
                    saved=json.loads((source/(name+'.json')).read_text())
                    assert actual==(saved if name=='results' else saved[0]),name
            else:
                path=source/'haswell.json'
                if '--record' not in sys.argv:assert path.exists()
                record(path,dict(pilot=pilot,paired=sample,crossover=alternate))
        finally:os.chdir(source)
