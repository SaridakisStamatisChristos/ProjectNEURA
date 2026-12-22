"""Recompute held-out choices by summing the listener's selected symbol scores."""
import json
from itertools import permutations
from pathlib import Path
import numpy as np
from continuation import ROOT, SEEDS, load, groups

result = json.loads(Path('continuation.json').read_text())
train,(x,y,sizes) = load()
assert [r['seed'] for r in result['rows']] == list(SEEDS)
print('train/test', sum(train[2]), sum(sizes))
perms = np.array(list(permutations(range(4))))
for row in result['rows']:
    with np.load(ROOT/f"{row['seed']}.npz") as ar:
        m = (x @ ar['A']).reshape(-1,4,8).argmax(2)
        scores = ar['B'].astype(float) @ y.T
        idx = ar['log'][:,0].reshape(-1,8,4)
        assert np.all(np.diff(np.sort(idx, axis=2), axis=2)>0)
        assert (np.searchsorted(train[2].cumsum(), idx, side='right')==np.arange(8)[:,None]).all()
    start = 0
    values = []
    for book,n in enumerate(sizes):
        g = groups(n, book, 16).reshape(16,-1)
        assert (np.sort(g)==np.arange(n)).all()
        g = g.reshape(-1,4)+start
        total = sum(scores[8*j+m[g,j,None],g[:,None,:]] for j in range(4))
        choices = total.argmax(2)
        assert (choices[:,perms]==np.arange(4)).mean()==.25
        values.append(float((choices==np.arange(4)).mean()))
        start += n
    assert row['per_book']==values and row['test']==np.mean(values)
print('Verified all choices aggregated per book and exhaustive message shuffles')
