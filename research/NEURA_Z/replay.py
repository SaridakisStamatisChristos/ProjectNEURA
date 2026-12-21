"""Portable replay of an extracted evidence archive. Training is opt-in."""
import os,subprocess,sys,hashlib
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
def run(*args):
    subprocess.run([sys.executable,*args],check=True)
if __name__=='__main__':
    train=sys.argv[1:]==['--train']
    if not train and sys.argv[1:]:raise SystemExit('use --train only to regenerate missing runs')
    if not train:
        for line in Path('SHA256SUMS').read_text().splitlines():
            digest,name=line.split('  ',1)
            assert hashlib.sha256((Path('..')/name).read_bytes()).hexdigest()==digest,name
    src=Path('../NEURA_U/p02/align.c')
    subprocess.run(['gcc','-O3','-shared','-fPIC',str(src),'-o',str(src.with_suffix('.so'))],check=True)
    run('smoke.py')
    if train and (Path('policies.json').exists() or Path('results.json').exists() or list(Path('data').glob('*.npz'))):
        raise SystemExit('Use a clean project checkout without generated results or locks for training')
    if train:run('run.py',*map(str,range(20001,20006)))
    run('score.py','pilot')
    run('audit.py','pilot')
    if train:run('run.py',*map(str,range(20101,20131)))
    run('score.py','lock')
    run('score.py','confirm')
    run('audit.py','confirm')
    run('analysis.py')
    run('portable.py','--pack')
