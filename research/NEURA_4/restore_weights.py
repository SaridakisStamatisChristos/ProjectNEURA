"""Reassemble the original NEURA v4 base weights and validate every saved stage."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

HERE = Path(__file__).resolve().parent
FILES = json.loads((HERE / 'society_manifest.json').read_text())['files']


def check(path, expected):
    with path.open('rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'Checksum mismatch for {path}')


def assemble(path, expected):
    if path.exists():
        check(path, expected)
        return
    parts = sorted(path.parent.glob(path.name + '.part-*'))
    if not parts:
        raise FileNotFoundError(f'Missing Git weight parts for {path}')
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        result = Path(tmp) / path.name
        with result.open('xb') as out:
            for part in parts:
                with part.open('rb') as src:
                    shutil.copyfileobj(src, out)
        check(result, expected)
        # Exclusive creation protects any concurrently saved checkpoint.
        with result.open('rb') as src, path.open('xb') as out:
            shutil.copyfileobj(src, out)


def validate():
    import numpy as np
    import society
    import dialogue
    import spontaneous
    import reciprocity

    for name, digest in FILES.items():
        path = HERE / name
        if path.name == 'world.npz':
            assemble(path, digest)
        if path.name in ('world.npz', 'learned.npz', 'state.npz'):
            check(path, digest)

    def verify(d, day):
        if int(d['days']) != day or not all(np.isfinite(v).all() for v in d.values()):
            raise ValueError(f'Invalid checkpoint at day {day}')

    for seed in society.SEEDS:
        rng = np.random.default_rng([seed, 99])
        d = society.load(society.ROOT / str(seed) / 'world.npz')
        verify(d, 12000)
        society.step(d, rng, 'intact', False)
        d = spontaneous.restore(seed)
        verify(d, 27000)
        dialogue.step(d, rng, 'intact', False)
        for arm in ('individual', 'shared'):
            d = spontaneous.restore(seed)
            d.update(society.load(spontaneous.ROOT / f'{seed}-{arm}' / 'state.npz'))
            verify(d, 33000)
            spontaneous.step(d, rng, 'free', False, arm == 'shared')
        for arm in reciprocity.ARMS:
            d = reciprocity.resume(seed)
            d.update(society.load(reciprocity.ROOT / f'{seed}-{arm}' / 'state.npz'))
            verify(d, 41000)
            reciprocity.step(d, rng, 'free', False, arm)
        print(f'{seed}: all 7 checkpoints verified and stepped in memory')


if __name__ == '__main__':
    os.chdir(HERE)
    validate()
