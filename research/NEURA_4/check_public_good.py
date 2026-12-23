"""Replay selected histories, then run the fixed analysis."""
import json
from pathlib import Path
import numpy as np
from check_checking import simulator, trend
from checking import ERRORS, World
from public_good import CONDITIONS, OUT, SEEDS, history, jobs


def compare(x, draws=2_000_000):
    """Two-sided sign-flip test with fixed random draws, and a 95% t interval."""
    x = np.asarray(x, float)
    assert len(x) == 48
    r, hits = np.random.default_rng(1), 0
    for _ in range(20):
        hits += (abs((r.integers(0, 2, (draws//20, 48), dtype='i1')*2.-1)@x) >= abs(x.sum())-1e-12).sum()
    half = 2.0117*x.std(ddof=1)/48**.5
    return dict(mean=float(x.mean()), low=float(x.mean()-half), high=float(x.mean()+half),
                positive=int((x > 0).sum()), p=float((hits+1)/(draws+1)))


def overrides():
    """Switching codes must set checking and leave lying habits alone."""
    w = World(9)
    w.run(6000, 1, keep=True, pool=2, optional=1)
    for code, expected in ((4, 0), (5, 1)):
        x, _ = w.run(3000, 2, pool=2, optional=1, defect=np.full(256, code))
        assert x['checked'].sum() == expected*x['replied'].sum()
        assert 0 < x['lies_to_others'].sum() < x['to_others'].sum()


if __name__ == '__main__':
    simulator()
    overrides()
    rows, plan = json.loads(OUT.read_text()), jobs()
    assert [(r['seed'], r['condition']) for r in rows] == plan
    for k in (6, 255, len(rows)-1):
        assert json.loads(json.dumps(history(plan[k]))) == rows[k]

    def get(field, name):
        return np.array([r[field] for r in rows if r['condition'] == name])

    primary = dict(
        lies_per_unit_error=compare(trend(ERRORS, np.array([get('lies', f'error_{e}') for e in ERRORS]).T)),
        lies_optional_minus_perfect=compare(get('lies', 'optional_0.03')-get('lies', 'error_0')),
        net_compulsory_minus_optional=compare(get('net', 'compulsory_0.01')-get('net', 'optional_0.01')),
        own_gain_from_not_checking=compare(get('switch_own', 'compulsory_0.01')))
    running = 0
    for rank, key in enumerate(sorted(primary, key=lambda k: primary[k]['p'])):
        running = max(running, min(1, (len(primary)-rank)*primary[key]['p']))
        primary[key]['holm'] = running
    secondary = dict(
        net_compulsory_minus_optional_003=compare(get('net', 'compulsory_0.03')-get('net', 'optional_0.03')),
        own_gain_from_not_checking_003=compare(get('switch_own', 'compulsory_0.03')),
        lies_optional_001_minus_perfect=compare(get('lies', 'optional_0.01')-get('lies', 'error_0')))
    for name in CONDITIONS:
        if name != 'answered':
            for f in ('lies', 'net'):
                secondary[f'{name}_{f}_minus_answered'] = compare(get(f, name)-get(f, 'answered'))
        if '_0.0' in name and not name.startswith('error'):
            secondary[name+'_partner_change'] = compare(get('switch_partner', name))
            secondary[name+'_own_change'] = compare(get('switch_own', name))
    cells = {name: {k: float(get(k, name).mean()) for k in ('net', 'silent', 'replies', 'lies', 'accuracy', 'checks', 'switch_own', 'switch_partner')}
             for name in CONDITIONS}
    result = json.dumps(dict(primary=primary, secondary=secondary, cells=cells), indent=1)+'\n'
    path = Path('public_good_summary.json')
    if path.exists():
        assert path.read_text() == result
    path.write_text(result)
    print(result)
