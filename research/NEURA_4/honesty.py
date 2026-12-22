"""Does memory protect honesty when agents may answer falsely?"""
import argparse
import ctypes
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import origin

N, FIRST, G = 16, 162, 168  # FIRST is the first of six deception habits.
SEEDS = tuple(range(60001, 60025))
VILLAGES, BUILD, DAYS, TEST, BINS = 16, 60000, 150000, 3000, 20
DEFAULT = dict(origin.DEFAULT, lying=1, capacity=3)
MEMORY = dict(none=dict(memory=0), answered={}, verified=dict(useful=1))
CONDITIONS = [(m, s) for m in MEMORY for s in ('zero', 'established')]+[('answered', 'cannot_lie'), ('verified', 'cannot_lie')]
FIELDS = origin.FIELDS+('to_rivals', 'lies_to_rivals', 'to_others', 'lies_to_others')
OUT = Path('honesty.json')


class Conf(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int) for k in
                'V days pool memory tied shared useful lexcopy mode bins lying capacity'.split()] + \
               [(k, ctypes.c_double) for k in 'cost lr obs decay rate ema beta sd lexsd'.split()] + \
               [('seed', ctypes.c_uint64)]


def build():
    path = Path(tempfile.mkdtemp())/'honesty.so'
    subprocess.run(['gcc', '-O3', '-march=native', '-ffast-math', '-fno-finite-math-only', '-shared', '-fPIC',
                    str(Path(__file__).resolve().parent/'honesty.c'), '-o', str(path), '-lm'], check=True)
    return ctypes.CDLL(str(path))


LIB = build()
ptr = origin.ptr


class World(origin.World):
    """An origin world whose agents also carry deception habits, mostly honest at first."""
    def __init__(self, seed):
        super().__init__(seed)
        extra = np.zeros((VILLAGES*N, G-FIRST))
        extra[:, :2] = -2  # About 12% lies.
        self.state['genome'] = np.concatenate((self.state['genome'], extra), axis=1)

    def run(self, days, seed, keep=False, defect=None, **conf):
        conf = {**DEFAULT, **conf}
        state = self.state if keep else {k: v.copy() for k, v in self.state.items()}
        if not keep:
            conf.update(lr=0, rate=0)
        out, curve = np.zeros((VILLAGES*N, len(FIELDS))), np.zeros((conf['bins'], 7))
        LIB.simulate(ctypes.byref(Conf(days=days, seed=seed, **conf)), ptr(self.drain),
                     ptr(None if defect is None else defect.astype('u1')),
                     *[ptr(v) for v in state.values()], ptr(out), ptr(curve))
        out[:, 0] /= days
        return dict(zip(FIELDS, out.T)), curve


ratio = origin.ratio


def history(job):
    seed, pool, (memory, start) = job
    conf = dict(MEMORY[memory], pool=pool, lying=int(start != 'cannot_lie'))
    w, key = World(seed), seed*100+pool
    if start == 'established':
        w.run(BUILD, key+10**8, keep=True, **dict(conf, lying=0))
    _, early = w.run(DAYS//2, key, keep=True, bins=BINS//2, **conf)
    late, c = w.run(DAYS//2, key+2*10**8, keep=True, bins=BINS//2, **conf)
    free, silent = (w.run(TEST, key+1, **dict(conf, mode=m))[0] for m in range(2))
    change = {}
    for code, name in ((1, 'refuse'), (2, 'always_lie'), (3, 'never_lie')):
        gains = []
        for k in range(2):  # One changed agent per partner pool, two disjoint choices.
            who = np.arange(VILLAGES*N) % pool == k
            gains.append(float((w.run(TEST, key+1, defect=who*code, **conf)[0]['net'][who]-free['net'][who]).mean()))
        change[name] = float(np.mean(gains))
    both = np.concatenate((early, c))
    answers = late['to_rivals'].sum()+late['to_others'].sum()
    return dict(seed=seed, pool=pool, memory=memory, start=start, net=float(late['net'].mean()),
                silent=float(silent['net'].mean()), accuracy=ratio(late, 'right', 'answered'),
                replies=ratio(late, 'replied', 'eligible'),
                lies=float((late['lies_to_rivals'].sum()+late['lies_to_others'].sum())/answers),
                lies_to_rivals=ratio(late, 'lies_to_rivals', 'to_rivals'),
                lies_to_others=ratio(late, 'lies_to_others', 'to_others'),
                after_help=ratio(late, 'replied_help', 'after_help'), after_miss=ratio(late, 'replied_miss', 'after_miss'),
                **change, reply_curve=(both[:, 1]/both[:, 0].clip(1)).round(4).tolist(),
                accuracy_curve=(both[:, 3]/both[:, 2].clip(1)).round(4).tolist(),
                lie_curve=(both[:, 6]/both[:, 1].clip(1)).round(4).tolist())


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
