"""Do reciprocal habits spread when agents copy better-paid peers?"""
import argparse
import ctypes
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from spontaneous import restore

N, P, NOUT = 16, 34, 11
FIELDS = ('net', 'eligible', 'replied', 'after_help', 'replied_help', 'after_miss', 'replied_miss',
          'uninformed', 'right', 'answered', 'answered_right')
SEEDS = tuple(range(40701, 40713))
CELLS = [(pool, start, memory) for pool in (2, 16) for start in ('naive', 'founders') for memory in (1, 0)]
VILLAGES, DAYS, TEST, COST = 16, 60000, 3000, .06
RATE, WINDOW, BETA, NOISE = .002, .003, 80, .3
OUT = Path('norms.json')


def build():
    path = Path(tempfile.mkdtemp())/'norms.so'
    subprocess.run(['gcc', '-O3', '-march=native', '-ffast-math', '-fno-finite-math-only', '-shared', '-fPIC',
                    str(Path(__file__).resolve().parent/'norms.c'), '-o', str(path), '-lm'], check=True)
    return ctypes.CDLL(str(path))


LIB = build()


class Net(ctypes.Structure):
    _fields_ = [(k, ctypes.c_void_p) for k in
                ('S', 'L', 'site', 'token', 'speak', 'move', 'ask', 'read', 'drain', 'askp', 'wordp')]


def ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def founders(kind):
    """The same starting habits go to memory and memory-blind societies."""
    p = np.zeros((VILLAGES*N, P))
    if kind == 'founders':
        p[:, [14, 19, 24, 29]] = -2          # Usually answer.
        p[:, 30:] = -1, 3, 0, 2              # Refuse after a refusal, if memory is readable.
    return p


class World:
    """One population's frozen language shared by several separate villages."""
    def __init__(self, seed, start='naive'):
        d = self.source = restore(seed)
        a = {k: np.ascontiguousarray(d[k], 'f4') for k in ('S', 'L', 'site', 'token', 'speak', 'move')}
        a.update({k: np.ascontiguousarray(d[k], 'f8') for k in ('ask', 'read', 'drain')})
        a.update(askp=np.zeros((N, 4, 9, 9)), wordp=np.zeros((N, 1024, 36)))
        self.arrays = a
        self.net = Net(*[ptr(a[k]) for k, _ in Net._fields_])
        LIB.tables(ctypes.byref(self.net), ptr(a['askp']), ptr(a['wordp']))

        def tile(x, t):
            return np.ascontiguousarray(np.broadcast_to(x, (VILLAGES,)+x.shape), t).copy()
        self.state = dict(reserve=tile(d['reserve'], 'f8'), hist=tile(d['history'], 'i4'),
                          episodes=tile(d['episodes'], 'i4'), clock=np.array([int(d['clock'])], 'i4'),
                          last=np.zeros((VILLAGES, N, N, 2)), rep=np.zeros((VILLAGES, N, N, 2)),
                          habits=founders(start), fit=np.full(VILLAGES*N, .5))

    def run(self, days, pool, memory, seed, learn=False, silent=False, defect=None, bins=1):
        state = self.state if learn else {k: v.copy() for k, v in self.state.items()}
        out, curve = np.zeros((VILLAGES*N, NOUT)), np.zeros((bins, 2))
        LIB.simulate(ctypes.byref(self.net), VILLAGES, days, pool, int(not memory),
                     *[ctypes.c_double(x) for x in (COST, RATE if learn else 0, WINDOW, BETA, NOISE)], int(silent),
                     None if defect is None else ptr(defect.astype('u1')), ctypes.c_uint64(seed),
                     *[ptr(v) for v in state.values()], ptr(out), ptr(curve), bins)
        out[:, 0] /= days
        return dict(zip(FIELDS, out.T)), (curve[:, 1]/curve[:, 0].clip(1)).tolist()


def ratio(x, a, b):
    return float(x[a].sum()/x[b].sum()) if x[b].sum() else None


def history(job):
    seed, (pool, start, memory) = job
    w = World(seed, start)
    key = seed*100+pool+(start == 'founders')*50  # Matched across memory conditions.
    first, c1 = w.run(DAYS//2, pool, memory, key, learn=True, bins=10)
    second, c2 = w.run(DAYS//2, pool, memory, key+10**8, learn=True, bins=10)
    free, _ = w.run(TEST, pool, memory, key+2*10**8)
    silent, _ = w.run(TEST, pool, memory, key+2*10**8, silent=True)
    change = []
    for k in range(2):  # One defector per partner pool, two disjoint choices.
        who = np.arange(VILLAGES*N) % pool == k
        test, _ = w.run(TEST, pool, memory, key+2*10**8, defect=who)
        change.append(float((test['net'][who]-free['net'][who]).mean()))
    # Move only these habits into the next population, which speaks another language.
    other = World(SEEDS[(SEEDS.index(seed)+1) % len(SEEDS)])
    other.state['habits'][:] = w.state['habits']
    moved, _ = other.run(TEST, pool, memory, key+3*10**8)
    hush, _ = other.run(TEST, pool, memory, key+3*10**8, silent=True)
    return dict(seed=seed, pool=pool, start=start, memory=memory, replies=c1+c2,
                net=float(second['net'].mean()), silent=float(silent['net'].mean()),
                final=float(free['net'].mean()), final_replies=ratio(free, 'replied', 'eligible'),
                after_help=ratio(free, 'replied_help', 'after_help'), after_miss=ratio(free, 'replied_miss', 'after_miss'),
                defection_gain=float(np.mean(change)), moved=float(moved['net'].mean()-hush['net'].mean()),
                habits=w.state['habits'].mean(0).tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    if OUT.exists():
        raise FileExistsError(OUT)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = []
        for row in pool.map(history, [(s, c) for s in SEEDS for c in CELLS]):
            rows.append(row)
            print(len(rows), row['seed'], flush=True)
    OUT.write_text(json.dumps(rows, indent=1)+'\n')
