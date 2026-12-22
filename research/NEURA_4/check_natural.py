"""Recompute greedy predictions by summing selected listener weight rows."""
import json
from pathlib import Path
import numpy as np

root = Path('natural_data')
result = json.loads(Path('natural.json').read_text())
with np.load(root/'counts.npz') as data:
    x = data['test'].astype('f')
    assert x.shape == (640,512) and data['train'].shape == (1920,512)
    assert (data['masked'] <= x).all()
assert [r['seed'] for r in result['rows']] == list(range(40401,40411))
for row in result['rows']:
    with np.load(root/f"{row['seed']}.npz") as data:
        m = (x @ data['A']).reshape(640, 4, 8).argmax(2)
        y = data['B'][m+np.arange(4)*8].sum(1).argmax(1)
        hits = (y.reshape(8,80) == np.arange(8)[:,None])
        assert hits.mean(1).tolist() == row['per_book']
        assert hits.mean() == row['test']
        print(row['seed'], 'books with no hits', (hits.sum(1)==0).sum(), 'distinct guesses', len(set(y)))
