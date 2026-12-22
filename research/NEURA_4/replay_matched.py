"""Recompute all evidence on an extracted archive, preserving original files."""
from matched import *
from paired_stats import analyze

if __name__=='__main__':
    assert json.loads(Path('locked.json').read_text())==lock()
    rows=json.loads(Path('paired.json').read_text())
    for pair,s in zip(rows,PAIRS,strict=True):
        assert assess(s)==pair
        with np.load(BASE/'partial'/f'{s}.npz') as a,np.load(BASE/'exact'/f'{s}.npz') as b:
            assert np.array_equal(a['log'][:,:4],b['log'][:,:4])
            assert np.array_equal(a['log'][:32],b['log'][:32])
    assert analyze(rows)==json.loads(Path('comparison.json').read_text())
    print('Verified training locks, matched draws, adaptation, predictions, edits and statistics')
