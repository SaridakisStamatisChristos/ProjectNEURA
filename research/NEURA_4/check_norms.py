"""Test the C simulator against the original networks and replay, then analyse."""
import argparse
import ctypes
import json
from pathlib import Path
import numpy as np
from check_refusal import compare
from norms import CELLS, LIB, OUT, SEEDS, World, history, ptr


def kernels(seed):
    w, r, worst = World(seed), np.random.default_rng(seed), 0
    d = w.source
    for _ in range(2000):
        i, peer = r.integers(16, size=2)
        loc, query, past, need = r.integers(4, size=4)
        code = ((loc*16+peer)*4+query)*4+past
        z = np.tanh(d['site'][i, loc]+.35*d['S'][i, code])@d['speak'][i]
        p = np.exp(z.reshape(4, 9))
        p = (p/p.sum(1, keepdims=True)).cumsum(1)
        worst = max(worst, abs(p.ravel()-w.arrays['wordp'][i, code]).max())
        msg = r.integers(0, 8, 4)
        msg[r.integers(1, 5):] = 8
        ok = msg < 8
        z = np.tanh(.35*d['L'][i, ((peer*4+need)*8+msg[0])*2+past % 2]
                    + (d['token'][i, range(4), msg % 8]*ok[:, None]).sum(0))@d['move'][i]
        out = np.zeros(4)
        LIB.hearer(ctypes.byref(w.net), int(i), int(peer), int(need), int(past), ptr(msg.astype('i4')), ptr(out))
        worst = max(worst, abs(z-out).max())
    assert worst < 1e-4, worst
    return float(worst)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=int, default=2, help='Histories to rerun in full')
    args = parser.parse_args()
    print('largest kernel difference', max(kernels(s) for s in SEEDS))
    rows = json.loads(OUT.read_text())
    assert [(r['seed'], (r['pool'], r['start'], r['memory'])) for r in rows] == [(s, c) for s in SEEDS for c in CELLS]
    for k in np.linspace(0, len(rows)-1, args.replay).astype(int):
        assert history((rows[k]['seed'], CELLS[k % len(CELLS)])) == rows[k]

    def get(field, **where):
        """One value per population, averaged over every other factor."""
        return np.array([np.mean([r[field] for r in rows if r['seed'] == s
                                  and all(r[k] == v for k, v in where.items())]) for s in SEEDS])

    primary = dict(memory=compare(get('net', memory=1)-get('net', memory=0)),
                   silence=compare(get('net', memory=1)-get('silent', memory=1)))
    small, large = sorted(primary, key=lambda k: primary[k]['p'])
    primary[small]['holm'] = min(1, 2*primary[small]['p'])
    primary[large]['holm'] = max(primary[small]['holm'], primary[large]['p'])
    cells = {}
    for pool, start, memory in CELLS:
        c = dict(pool=pool, start=start, memory=memory)
        g = [r for r in rows if all(r[k] == v for k, v in c.items())]
        replies = np.array([r['replies'][10:] for r in g])
        cells[f'{pool}-{start}-{"memory" if memory else "blind"}'] = dict(
            versus_silence=compare(get('net', **c)-get('silent', **c)), replies=float(replies.mean()),
            high=float((replies > .8).mean()), low=float((replies < .2).mean()),
            defection_gain=compare(get('defection_gain', **c)), moved=compare(get('moved', **c)),
            **{k: float(np.mean([r[k] for r in g if r[k] is not None])) for k in ('net', 'silent', 'after_help', 'after_miss')})
        if memory:
            cells[f'{pool}-{start}-memory']['versus_blind'] = compare(get('net', **c)-get('net', **dict(c, memory=0)))
    result = json.dumps(dict(primary=primary, cells=cells), indent=1)+'\n'
    path = Path('norms_summary.json')
    if path.exists():
        assert path.read_text() == result
    path.write_text(result)
    print(result)
