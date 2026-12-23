"""Fixed partners only: confirm the lying effects and test who gains from checking."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from checking import DAYS, ERRORS, N, TEST, VILLAGES, World

SEEDS = tuple(range(80001, 80049))
CONDITIONS = {**{f'error_{e}': dict(error=e) for e in ERRORS}, 'answered': dict(useful=0),
              **{f'{kind}_{c}': dict(optional=int(kind == 'optional'), checkcost=c)
                 for c in (.01, .03) for kind in ('optional', 'compulsory')}}
OUT = Path('public_good.json')


def history(job):
    seed, name = job
    w, key, conf = World(seed), seed*100+2, dict(CONDITIONS[name], pool=2)
    w.run(DAYS//2, key, keep=True, **conf)
    _, c = w.run(DAYS//2, key+2*10**8, keep=True, **conf)
    free, silent = (w.run(TEST, key+1, **dict(conf, mode=m))[0] for m in range(2))
    own, partner = [], []
    code = 5 if name.startswith('optional') else 4  # Always check, or never check.
    for k in range(2):  # One changed agent in every pair, then the other one.
        who = np.arange(VILLAGES*N) % 2 == k
        change = w.run(TEST, key+1, defect=who*code, **conf)[0]['net']-free['net']
        own.append(float(change[who].mean()))
        partner.append(float(change[~who].mean()))
    c = c[0]
    return dict(seed=seed, condition=name, net=c[4]/c[5], silent=float(silent['net'].mean()), replies=c[1]/c[0],
                lies=c[6]/c[1], accuracy=c[3]/c[2], checks=c[7]/c[1],
                switch_own=float(np.mean(own)), switch_partner=float(np.mean(partner)))


def jobs():
    return [(s, c) for s in SEEDS for c in CONDITIONS]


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
            print(len(rows), row['seed'], flush=True)
    OUT.write_text(json.dumps(rows)+'\n')
