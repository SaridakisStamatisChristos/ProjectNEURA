"""Reproduce the v4 social experiments without writing into the checkout."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / 'society_manifest.json').read_text())
SEEDS = (40701, 40702, 40703)
STAGES = [('spontaneous', 'check_contact', ('shared', 'individual')),
          ('reciprocity', 'check_reciprocity', ('delayed', 'myopic', 'blind'))]


def verify(path, expected):
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != expected:
        raise ValueError(f'Checksum mismatch for {path}')


def run(work, archive=None, smoke=False):
    import numpy as np
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        raise RuntimeError('Checks require Python assertions')
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1')

    def call(script, *args):
        subprocess.run([sys.executable, str(HERE / (script + '.py')), *map(str, args)],
                       cwd=work, env=env, check=True)

    for name, digest in LOCK['files'].items():
        if '/' not in name:
            verify(HERE / name, digest)
    if smoke:
        import dialogue, spontaneous, reciprocity, society
        from check_contact import verify as check_events
        # Short synthetic fixtures exercise all transitions without raw evidence.
        for module in (dialogue, spontaneous, reciprocity):
            module.TRAIN = module.TEST = 8
        seed = SEEDS[0]
        (work / 'society_data' / str(seed)).mkdir(parents=True)
        d = society.fresh(seed)
        society.run(d, np.random.default_rng(seed), 8, learning=True)
        np.savez(work / 'society_data' / str(seed) / 'world.npz', **d)
        old = Path.cwd()
        try:
            os.chdir(work)
            dialogue.experiment(seed)
            for script, _, arms in STAGES:
                for arm in arms:
                    mod = sys.modules[script]
                    mod.experiment(seed, arm)
                    logs = society.load(mod.ROOT / f'{seed}-{arm}' / 'logs.npz')
                    for mode, log in logs.items():
                        check_events(log[:, :, :17], mode)
        finally:
            os.chdir(old)
        return
    if archive:
        verify(archive, LOCK['sha256'])
        with ZipFile(archive) as z:
            for name, digest in LOCK['files'].items():
                if '/' in name:
                    verify(Path(z.extract(name, work)), digest)
    else:
        call('society')
        for seed in SEEDS:
            call('dialogue', seed)
        for script, _, arms in STAGES:
            for arm in arms:
                for seed in SEEDS:
                    call(script, seed, arm)
    jobs = [('society', '--replay', '--seed', seed) for seed in SEEDS]
    jobs.extend((script,) for script in ('check_society', 'probe_society', 'check_dialogue',
                                         'check_contact', 'partners', 'check_reciprocity', 'diagnostic'))
    jobs.extend((check, seed, arm) for _, check, arms in STAGES
                for arm in arms for seed in SEEDS)
    with ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
        futures = [pool.submit(call, *job) for job in jobs]
        for future in futures:
            future.result()
    for name, digest in LOCK['files'].items():
        if '/' not in name and name.endswith('.json'):
            verify(work / name, digest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--smoke', action='store_true')
    group.add_argument('--archive', type=Path)
    group.add_argument('--rebuild', type=Path, help='New output directory')
    args = parser.parse_args()
    if args.rebuild:
        args.rebuild.mkdir(parents=True, exist_ok=False)
        run(args.rebuild.resolve())
    else:
        with tempfile.TemporaryDirectory() as temp:
            run(Path(temp), args.archive, args.smoke)
    print('PASS')
