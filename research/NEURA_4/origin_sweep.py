"""Exploratory: halve or double one setting at a time on six further populations."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import origin

CHANGES = [(k, origin.DEFAULT[k]*f) for k in ('cost', 'rate', 'sd', 'lr') for f in (.5, 2)]
SEEDS = range(50101, 50107)


def one(job):
    (key, value), memory, pool, seed = job
    w = origin.World(seed)
    conf = {key: value, 'memory': memory, 'pool': pool}
    _, c = w.run(origin.DAYS, seed*100+pool, keep=True, bins=2, **conf)
    silent, _ = w.run(origin.TEST, seed*100+pool+1, mode=1, **conf)
    return dict(setting=key, value=value, memory=memory, pool=pool, seed=seed, gain=float(c[1, 4]/c[1, 5]-silent['net'].mean()),
                accuracy=float(c[1, 3]/max(1, c[1, 2])), replies=float(c[1, 1]/max(1, c[1, 0])))


if __name__ == '__main__':
    jobs = [(c, m, p, s) for c in CHANGES for m in (1, 0) for p in (2, 16) for s in SEEDS]
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(one, jobs))
    Path('origin_sweep.json').write_text(json.dumps(rows)+'\n')
    for (key, value) in CHANGES:
        for p in (2, 16):
            g = {m: [r for r in rows if (r['setting'], r['value'], r['pool'], r['memory']) == (key, value, p, m)] for m in (1, 0)}
            d = np.array([a['gain']-b['gain'] for a, b in zip(g[1], g[0])])
            print(key, value, 'pool', p, *[f"{'memory' if m else 'hidden'}: gain {np.mean([r['gain'] for r in g[m]]):+.3f} "
                  f"accuracy {np.mean([r['accuracy'] for r in g[m]]):.2f} replies {np.mean([r['replies'] for r in g[m]]):.2f};" for m in (1, 0)],
                  f'memory better in {(d > 0).sum()}/6')
