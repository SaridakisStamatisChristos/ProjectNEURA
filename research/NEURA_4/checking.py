"""Does honesty survive when checking an answer is fallible, costly and optional?"""
import argparse
import ctypes
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import honesty

N, FIRST, G = 16, 168, 173  # FIRST is the first of five checking habits.
SEEDS, SWEEP_SEEDS = tuple(range(70001, 70025)), tuple(range(70101, 70107))
VILLAGES, DAYS, TEST, BINS = 16, 150000, 3000, 20
DEFAULT = dict(honesty.DEFAULT, useful=1, optional=0, checkcost=0, error=0)
ERRORS, COSTS = (0, .05, .1, .2, .4), (0, .01, .03)
CONDITIONS = {'answered': dict(useful=0), **{f'error_{e}': dict(error=e) for e in ERRORS},
              **{f'cost_{c}': dict(optional=1, checkcost=c) for c in COSTS}}
CHANGES = [(k, honesty.DEFAULT[k]*f) for k in ('cost', 'rate', 'sd', 'lr') for f in (.5, 2)]
FIELDS = honesty.FIELDS+('checked',)
OUT = Path('checking.json')


class Conf(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int) for k in
                'V days pool memory tied shared useful lexcopy mode bins lying capacity optional'.split()] + \
               [(k, ctypes.c_double) for k in 'checkcost error cost lr obs decay rate ema beta sd lexsd'.split()] + \
               [('seed', ctypes.c_uint64)]


def build():
    path = Path(tempfile.mkdtemp())/'checking.so'
    subprocess.run(['gcc', '-O3', '-march=native', '-ffast-math', '-fno-finite-math-only', '-shared', '-fPIC',
                    str(Path(__file__).resolve().parent/'checking.c'), '-o', str(path), '-lm'], check=True)
    return ctypes.CDLL(str(path))


LIB = build()
ptr, ratio = honesty.ptr, honesty.ratio


class World(honesty.World):
    """An honesty world whose agents also decide whether to check, usually yes at first."""
    def __init__(self, seed, check=2.):
        super().__init__(seed)
        extra = np.zeros((VILLAGES*N, G-FIRST))
        extra[:, 0] = check
        self.state['genome'] = np.concatenate((self.state['genome'], extra), axis=1)

    def run(self, days, seed, keep=False, defect=None, **conf):
        conf = {**DEFAULT, **conf}
        state = self.state if keep else {k: v.copy() for k, v in self.state.items()}
        if not keep:
            conf.update(lr=0, rate=0)
        out, curve = np.zeros((VILLAGES*N, len(FIELDS))), np.zeros((conf['bins'], 8))
        LIB.simulate(ctypes.byref(Conf(days=days, seed=seed, **conf)), ptr(self.drain),
                     ptr(None if defect is None else defect.astype('u1')),
                     *[ptr(v) for v in state.values()], ptr(out), ptr(curve))
        out[:, 0] /= days
        return dict(zip(FIELDS, out.T)), curve


def measure(seed, pool, conf, bins=BINS):
    w, key = World(seed), seed*100+pool
    conf = dict(conf, pool=pool)
    _, early = w.run(DAYS//2, key, keep=True, bins=bins//2, **conf)
    late, c = w.run(DAYS//2, key+2*10**8, keep=True, bins=bins//2, **conf)
    free, silent = (w.run(TEST, key+1, **dict(conf, mode=m))[0] for m in range(2))
    gains = []
    for k in range(2):  # One permanent liar per partner pool, two disjoint choices.
        who = np.arange(VILLAGES*N) % pool == k
        gains.append(float((w.run(TEST, key+1, defect=who*2, **conf)[0]['net'][who]-free['net'][who]).mean()))
    both, half = np.concatenate((early, c)), c.sum(0)
    row = dict(seed=seed, pool=pool, net=float(late['net'].mean()), silent=float(silent['net'].mean()),
               replies=half[1]/half[0], lies=half[6]/half[1], accuracy=half[3]/half[2], checks=half[7]/half[1],
               lies_to_rivals=ratio(late, 'lies_to_rivals', 'to_rivals'),
               lies_to_others=ratio(late, 'lies_to_others', 'to_others'), always_lie=float(np.mean(gains)))
    curves = {name: (both[:, a]/both[:, b].clip(1)).round(4).tolist()
              for name, a, b in (('reply_curve', 1, 0), ('lie_curve', 6, 1), ('check_curve', 7, 1))}
    return row, curves


def history(job):
    kind, seed, pool, name = job
    if kind == 'main':
        row, curves = measure(seed, pool, CONDITIONS[name])
        return dict(kind=kind, condition=name, **row, **curves)
    (key, value), memory = name
    row, _ = measure(seed, pool, {key: value, 'useful': int(memory == 'verified')}, bins=2)
    return dict(kind=kind, setting=key, value=value, memory=memory, **row)


def jobs():
    return [('main', s, p, c) for s in SEEDS for p in (2, 16) for c in CONDITIONS] + \
           [('sweep', s, p, (c, m)) for c in CHANGES for p in (2, 16) for s in SWEEP_SEEDS for m in ('answered', 'verified')]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    if OUT.exists():
        raise FileExistsError(OUT)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = []
        for row in pool.map(history, jobs()):
            rows.append(row)
            print(len(rows), row['kind'], row['seed'], flush=True)
    OUT.write_text(json.dumps(rows)+'\n')
