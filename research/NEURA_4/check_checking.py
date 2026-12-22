"""Check the simulator against honesty.c and known rates, replay, then analyse."""
import argparse
from itertools import product
import json
from pathlib import Path
import numpy as np
from check_origin import compare
import honesty
from checking import CHANGES, CONDITIONS, COSTS, ERRORS, FIRST, OUT, SEEDS, World, history, jobs


def simulator():
    for pool in (2, 16):
        for old, new, check in ((dict(useful=1), {}, 2), (dict(useful=0), dict(optional=1), -1e6)):
            a, b = honesty.World(7), World(7, check)
            x, cx = a.run(12000, 5, keep=True, bins=4, pool=pool, **old)
            y, cy = b.run(12000, 5, keep=True, bins=4, pool=pool, **new)
            for key in x:
                np.testing.assert_allclose(x[key], y[key], rtol=1e-9)
            np.testing.assert_allclose(cx, cy[:, :7], rtol=1e-9)
            np.testing.assert_allclose(a.state['genome'], b.state['genome'][:, :FIRST], atol=1e-6)
            assert (y['checked'].sum() == 0) == (check < 0)
    # Fixed habits and a perfect vocabulary: check rate, its cost and the effect of errors are known.
    w = World(8, np.log(.7/.3))
    g = w.state['genome']
    g[:, 34:162] = 0
    for table in (0, 64):
        for k in range(4):
            g[:, 34+table+k*8+k] = g[:, 34+table+k*8+k+4] = 40
    g[:, 162:164] = -1e6
    x, _ = w.run(20000, 3, optional=1)
    y, _ = w.run(20000, 3, optional=1, checkcost=.03)
    rate = x['checked'].sum()/x['replied'].sum()
    assert abs(rate-.7) < .005
    np.testing.assert_allclose(x['net']-y['net'], .03*x['checked']/20000, atol=1e-9)
    # All answers are true, so remembered refusals after an answer come only from errors.
    seen = [w.run(20000, 3, error=e, memory=1)[0] for e in (0, .2)]
    blamed = [v['after_miss'].sum()/v['eligible'].sum() for v in seen]
    answered = seen[0]['replied'].sum()/seen[0]['eligible'].sum()
    print('check rate', rate, 'share of asks after a bad mark', blamed, 'answered share', answered)
    # Bad marks rise by the error rate times the share of requests that were answered.
    assert abs((blamed[1]-blamed[0])-.2*answered) < .02


def trend(levels, values):
    x = np.array(levels)-np.mean(levels)
    return values@x/(x@x)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulator', action='store_true', help='Only test the simulator')
    args = parser.parse_args()
    simulator()
    print('simulator checks passed')
    if args.simulator:
        raise SystemExit
    rows = json.loads(OUT.read_text())
    plan = jobs()
    assert len(rows) == len(plan) and all((r['kind'], r['seed'], r['pool']) == j[:3] for r, j in zip(rows, plan))
    for k in (5, 300, len(rows)-1):
        assert json.loads(json.dumps(history(plan[k]))) == rows[k]
    main = [r for r in rows if r['kind'] == 'main']

    def get(field, name, pool=None):
        return np.array([np.mean([r[field] for r in main if r['seed'] == s and r['condition'] == name
                                  and pool in (None, r['pool'])]) for s in SEEDS])

    costly = f'cost_{COSTS[-1]}'
    primary = dict(
        lies_per_unit_error=compare(trend(ERRORS, np.array([get('lies', f'error_{e}') for e in ERRORS]).T)),
        checks_costly_minus_free=compare(get('checks', costly)-get('checks', 'cost_0')),
        lies_costly_minus_perfect=compare(get('lies', costly)-get('lies', 'error_0')),
        net_costly_minus_answered=compare(get('net', costly)-get('net', 'answered')))
    running = 0
    for rank, key in enumerate(sorted(primary, key=lambda k: primary[k]['p'])):
        running = max(running, min(1, (len(primary)-rank)*primary[key]['p']))
        primary[key]['holm'] = running
    secondary = {}
    for name in CONDITIONS:
        if name != 'answered':
            secondary[name+'_lies_minus_answered'] = compare(get('lies', name)-get('lies', 'answered'))
            secondary[name+'_net_minus_answered'] = compare(get('net', name)-get('net', 'answered'))
        secondary[name+'_always_lie'] = compare(get('always_lie', name))
    cells = {}
    for p, name in product((2, 16), CONDITIONS):
        g = [r for r in main if r['pool'] == p and r['condition'] == name]
        end = np.array([[np.mean(r[k][-2:]) for k in ('reply_curve', 'lie_curve')] for r in g])
        lapse = 0  # Honest and spoken, then checking below 20%, then deceptive and spoken.
        for r in g:
            a, b, c = (np.array(r[k]) for k in ('reply_curve', 'lie_curve', 'check_curve'))
            honest = [i for i in range(20) if a[i] > .5 and b[i] < .05]
            idle = [i for i in range(20) if honest and i >= honest[0] and c[i] < .2]
            lapse += bool(idle and any(a[i] > .5 and b[i] > .15 for i in range(idle[0], 20)))
        cells[f'{p}-{name}'] = dict(
            versus_silence=compare(get('net', name, p)-get('silent', name, p)),
            **{k: float(np.mean([r[k] for r in g])) for k in ('replies', 'lies', 'accuracy', 'checks', 'always_lie')},
            honest=int(((end[:, 0] > .8) & (end[:, 1] < .05)).sum()),
            deceptive=int(((end[:, 0] > .8) & (end[:, 1] > .15)).sum()), quiet=int((end[:, 0] < .2).sum()), lapse=lapse)
    sweep = []
    for (key, value), p in product(CHANGES, (2, 16)):
        g = {m: [r for r in rows if r['kind'] == 'sweep' and (r['setting'], r['value'], r['pool'], r['memory']) == (key, value, p, m)]
             for m in ('answered', 'verified')}
        d = {f: np.array([b[f]-a[f] for a, b in zip(g['answered'], g['verified'])]) for f in ('lies', 'net')}
        sweep.append(dict(setting=key, value=value, pool=p, lies=float(d['lies'].mean()), fewer_lies=int((d['lies'] < 0).sum()),
                          net=float(d['net'].mean()), higher_net=int((d['net'] > 0).sum())))
    result = json.dumps(dict(primary=primary, secondary=secondary, cells=cells, sweep=sweep), indent=1)+'\n'
    path = Path('checking_summary.json')
    if path.exists():
        assert path.read_text() == result
    path.write_text(result)
    print(result)
