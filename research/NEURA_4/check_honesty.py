"""Check the lying option against known answers and origin.c, replay, then analyse."""
import argparse
from itertools import product
import json
from pathlib import Path
import numpy as np
from check_origin import compare
import origin
from honesty import CONDITIONS, FIRST, MEMORY, OUT, SEEDS, World, history, ratio


def simulator():
    # Without lying, results must equal the earlier simulator, learning and copying included.
    for pool, conf in product((2, 16), MEMORY.values()):
        a, b = origin.World(7), World(7)
        (x, cx), (y, cy) = (w.run(12000, 5, keep=True, bins=4, pool=pool, **conf, **k) for w, k in ((a, {}), (b, dict(lying=0))))
        for key in x:
            np.testing.assert_allclose(x[key], y[key], rtol=1e-9)
        np.testing.assert_allclose(cx, cy[:, :6], rtol=1e-9)
        np.testing.assert_allclose(a.state['genome'], b.state['genome'][:, :FIRST], atol=1e-6)
    # With a perfect shared vocabulary every number is known in advance.
    w = World(8)
    g = w.state['genome']
    g[:, 34:FIRST] = 0
    for table in (0, 64):
        for k in range(4):
            g[:, 34+table+k*8+k] = 40
            g[:, 34+table+k*8+k+4] = 40
    for rival, other in ((.9, .2), (.05, .5)):
        g[:, FIRST:FIRST+2] = np.log(rival/(1-rival)), np.log(other/(1-other))
        x, _ = w.run(20000, 3, pool=16)
        got = ratio(x, 'lies_to_rivals', 'to_rivals'), ratio(x, 'lies_to_others', 'to_others')
        lies = (x['lies_to_rivals'].sum()+x['lies_to_others'].sum())/(x['to_rivals'].sum()+x['to_others'].sum())
        print('lie rates', got, 'expected', (rival, other), 'accuracy', ratio(x, 'right', 'answered'), 'expected', 1-lies)
        assert np.allclose(got, (rival, other), atol=.005) and abs(ratio(x, 'right', 'answered')-(1-lies)) < .005
    for code, expected in ((2, 1), (3, 0)):
        x, _ = w.run(3000, 4, defect=np.full(256, code))
        assert ratio(x, 'lies_to_rivals', 'to_rivals') == ratio(x, 'lies_to_others', 'to_others') == expected


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulator', action='store_true', help='Only test the simulator')
    args = parser.parse_args()
    simulator()
    print('simulator checks passed')
    if args.simulator:
        raise SystemExit
    rows = json.loads(OUT.read_text())
    jobs = [(s, p, c) for s in SEEDS for p in (2, 16) for c in CONDITIONS]
    assert [(r['seed'], r['pool'], (r['memory'], r['start'])) for r in rows] == jobs
    for k in (3, len(rows)//2+5, len(rows)-1):
        assert json.loads(json.dumps(history(jobs[k]))) == rows[k]

    def get(field, memory, pool=None, start=None):
        """One value per population, averaged over the other factors."""
        starts = (start,) if start else ('zero', 'established')
        return np.array([np.mean([r[field] for r in rows if r['seed'] == s and r['memory'] == memory
                                  and r['start'] in starts and pool in (None, r['pool'])]) for s in SEEDS])

    primary = {f'verified_minus_answered_{f}': compare(get(f, 'verified')-get(f, 'answered')) for f in ('lies', 'accuracy', 'net')}
    primary['answered_rivals_minus_others_lies'] = compare(get('lies_to_rivals', 'answered')-get('lies_to_others', 'answered'))
    running = 0
    for rank, key in enumerate(sorted(primary, key=lambda k: primary[k]['p'])):
        running = max(running, min(1, (len(primary)-rank)*primary[key]['p']))
        primary[key]['holm'] = running
    secondary = {}
    for m in MEMORY:
        secondary[m+'_versus_silence'] = compare(get('net', m)-get('silent', m))
        for k in ('refuse', 'always_lie', 'never_lie'):
            secondary[f'{m}_{k}'] = compare(get(k, m))
        if m != 'answered':
            secondary[m+'_rivals_minus_others_lies'] = compare(get('lies_to_rivals', m)-get('lies_to_others', m))
        if m != 'none':
            secondary[m+'_cost_of_lying'] = compare(get('net', m)-get('net', m, start='cannot_lie'))
            secondary[m+'_minus_none_net'] = compare(get('net', m)-get('net', 'none'))
    cells = {}
    for p, (m, s) in product((2, 16), CONDITIONS):
        g = [r for r in rows if (r['pool'], r['memory'], r['start']) == (p, m, s)]
        end = np.array([[np.mean(r[k][-2:]) for k in ('reply_curve', 'lie_curve', 'accuracy_curve')] for r in g])
        cells[f'{p}-{m}-{s}'] = dict(
            versus_silence=compare(get('net', m, p, s)-get('silent', m, p, s)),
            **{k: float(np.mean([r[k] for r in g if r[k] is not None])) for k in
               ('replies', 'lies', 'lies_to_rivals', 'lies_to_others', 'accuracy', 'refuse', 'always_lie', 'never_lie')},
            spoken_honest=int(((end[:, 0] > .8) & (end[:, 1] < .05) & (end[:, 2] > .9)).sum()),
            spoken_deceptive=int(((end[:, 0] > .8) & (end[:, 1] > .15)).sum()), quiet=int((end[:, 0] < .2).sum()))
    result = json.dumps(dict(primary=primary, secondary=secondary, cells=cells), indent=1)+'\n'
    path = Path('honesty_summary.json')
    if path.exists():
        assert path.read_text() == result
    path.write_text(result)
    print(result)
