"""Can agents paid only for their own harvest invent a language and keep using it?"""
import argparse
import ctypes
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np

N, B, W, G = 16, 34, 128, 162
SEEDS = tuple(range(50001, 50025))
VILLAGES, DAYS, TEST, BINS = 16, 150000, 3000, 20
DEFAULT = dict(V=VILLAGES, pool=16, memory=1, tied=1, shared=0, useful=0, lexcopy=1, mode=0, bins=1,
               cost=.06, lr=.5, obs=0, decay=0, rate=.002, ema=.003, beta=80, sd=.3, lexsd=.1)
CONDITIONS = dict(full={}, no_memory=dict(memory=0), separate=dict(tied=0), words_not_copied=dict(lexcopy=0),
                  no_learning=dict(lr=0), cooperative=dict(shared=1))
FIELDS = ('net', 'eligible', 'replied', 'after_help', 'replied_help', 'after_miss', 'replied_miss', 'answered', 'right')
OUT = Path('origin.json')


class Conf(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int) for k in
                'V days pool memory tied shared useful lexcopy mode bins'.split()] + \
               [(k, ctypes.c_double) for k in 'cost lr obs decay rate ema beta sd lexsd'.split()] + \
               [('seed', ctypes.c_uint64)]


def build():
    path = Path(tempfile.mkdtemp())/'origin.so'
    subprocess.run(['gcc', '-O3', '-march=native', '-ffast-math', '-fno-finite-math-only', '-shared', '-fPIC',
                    str(Path(__file__).resolve().parent/'origin.c'), '-o', str(path), '-lm'], check=True)
    return ctypes.CDLL(str(path))


LIB = build()


def ptr(a):
    return None if a is None else a.ctypes.data_as(ctypes.c_void_p)


class World:
    """Villages whose agents start with random, meaningless vocabularies."""
    def __init__(self, seed):
        r, a = np.random.default_rng([seed, 501]), VILLAGES*N
        genome = np.zeros((a, G))
        genome[:, B:] = r.normal(0, .1, (a, W))
        self.drain = r.uniform(.055, .105, (a, 4))
        self.state = dict(reserve=r.uniform(2, 4, (a, 4)), last=np.zeros((VILLAGES, N, N, 2)),
                          rep=np.zeros((VILLAGES, N, N, 2)), genome=genome, trace=np.zeros((a, W)),
                          base=np.full((a, 2), .4), fit=np.full(a, .5))

    def run(self, days, seed, keep=False, defect=None, **conf):
        conf = {**DEFAULT, **conf}
        state = self.state if keep else {k: v.copy() for k, v in self.state.items()}
        if not keep:
            conf.update(lr=0, rate=0)
        out, curve = np.zeros((VILLAGES*N, len(FIELDS))), np.zeros((conf['bins'], 6))
        LIB.simulate(ctypes.byref(Conf(days=days, seed=seed, **conf)), ptr(self.drain),
                     ptr(None if defect is None else defect.astype('u1')),
                     *[ptr(v) for v in state.values()], ptr(out), ptr(curve))
        out[:, 0] /= days
        return dict(zip(FIELDS, out.T)), curve


def ratio(x, a, b):
    return float(x[a].sum()/x[b].sum()) if x[b].sum() else None


def history(job):
    seed, pool, name = job
    conf = dict(CONDITIONS[name], pool=pool)
    w, key = World(seed), seed*100+pool
    _, c = w.run(DAYS, key, keep=True, bins=BINS, **conf)
    free, silent, garbled = (w.run(TEST, key+1, **dict(conf, mode=m))[0] for m in range(3))
    gain = []
    for k in range(2):
        who = np.arange(VILLAGES*N) % pool == k
        gain.append(float((w.run(TEST, key+1, defect=who, **conf)[0]['net'][who]-free['net'][who]).mean()))
    half = c[BINS//2:].sum(0)
    return dict(seed=seed, pool=pool, condition=name, net=half[4]/half[5], silent=float(silent['net'].mean()),
                accuracy=half[3]/half[2] if half[2] else None, replies=half[1]/half[0] if half[0] else None,
                final=float(free['net'].mean()), garbled=float(garbled['net'].mean()),
                garbled_accuracy=ratio(garbled, 'right', 'answered'), defection_gain=float(np.mean(gain)),
                after_help=ratio(free, 'replied_help', 'after_help'), after_miss=ratio(free, 'replied_miss', 'after_miss'),
                reply_curve=(c[:, 1]/c[:, 0].clip(1)).round(4).tolist(),
                accuracy_curve=(c[:, 3]/c[:, 2].clip(1)).round(4).tolist(),
                # Eight agents, one from every other village: enough to compare vocabularies.
                words=w.state['genome'][::2*N, B:].round(3).tolist() if name == 'full' else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    if OUT.exists():
        raise FileExistsError(OUT)
    jobs = [(s, p, c) for s in SEEDS for p in (2, 16) for c in CONDITIONS]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = []
        for row in pool.map(history, jobs):
            rows.append(row)
            print(len(rows), row['seed'], flush=True)
    OUT.write_text(json.dumps(rows)+'\n')
