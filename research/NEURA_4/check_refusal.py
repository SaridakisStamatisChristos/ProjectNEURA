"""Audit logs independently of the simulator, then run the fixed analysis."""
from itertools import product
import json
from pathlib import Path
import numpy as np
from check_contact import verify
from refusal import ROOT, SEEDS, ARMS, MODES, KEYS, TRAIN, N, I, COST, load, resume, run

RECORDED = Path(__file__).resolve().parent/'reciprocity_data'


def histories(log, last, rep, arm):
    """Rebuild every private record from public events, one event at a time."""
    last, rep = last.copy(), rep.copy()
    k = last.shape[2]
    for day in log:
        seen = [np.concatenate((last[int(day[i, 4]), i], rep[int(day[i, 4]), i])) for i in I]
        assert np.array_equal(np.array(seen), day[:, 17:])
        for i in I:
            when, scout, sent, accepted, answered = day[i, [3, 4, 6, 7, 9]]
            if not sent or (arm.endswith('aware') and not (accepted and when < 3)):
                continue
            out = np.array([answered, 1-answered]) if k == 2 else np.array([2*answered-1])
            last[i, int(scout)] = out
            rep[i, int(scout)] += .25*(out-rep[i, int(scout)])
    return last, rep


def probe(log, state):
    """Exact reply probability with only the latest recorded outcome changed."""
    k = state['last'].shape[2]
    day, client = np.where((log[:, :, 7] == 1) & (log[:, :, 3] < 3) & (log[:, :, 17:17+k] != 0).any(2))
    e = log[day, client]
    scout, when = e[:, 4].astype(int), e[:, 3].astype(int)
    z = state['reply'][scout, when]
    accept = (np.exp(z[:, :4])*(np.arange(4) > when[:, None])).sum(1)
    prior = e[:, 17+k:]-.25*e[:, 17:17+k]
    levels = dict(help=[1, 0], neutral=[0, 0], miss=[0, 1]) if k == 2 else dict(help=[1], neutral=[0], miss=[-1])
    out = dict(n=len(e))
    for name, value in levels.items():
        value = np.array(value, float)
        x = np.concatenate((np.broadcast_to(value, prior.shape), prior+.25*value), axis=1)
        decline = z[:, 4]+state['identity'][scout, client]+(x*state['social'][scout]).sum(1)
        out[name] = float((accept/(accept+np.exp(decline))).mean())
    return out


def summary(log):
    known, when, sent, accepted, reply, answered, win = log[:, :, [0, 3, 6, 7, 8, 9, 11]].transpose(2, 0, 1)
    ok = (accepted == 1) & (when < 3)
    unanswered = (sent == 1) & (answered == 0)
    return dict(net=float((win-COST*(sent+(reply < 4))).mean()), harvest=float(win.mean()),
                replies=float((reply[ok] < 4).mean()) if ok.any() else None,
                unanswerable=float((~ok)[unanswered].mean()) if unanswered.any() else None)


def audit(seed, arm):
    path = ROOT/f'{seed}-{arm}'
    state, logs = load(path/'state.npz'), load(path/'logs.npz')
    assert state['days'] == 33000+TRAIN and all(np.isfinite(state[k]).all() for k in KEYS)
    zero = np.zeros_like(state['last'])
    for mode, log in logs.items():
        verify(log[:, :, :17], mode)
        if mode == 'train':
            last, rep = histories(log, zero, zero, arm)
            assert np.array_equal(last, state['last']) and np.array_equal(rep, state['rep'])
        else:
            histories(log, state['last'], state['rep'], arm)
            assert np.array_equal(log[:, :, [0, 12]], logs['free'][:, :, [0, 12]])
            d = resume(seed, arm)
            d.update({k: v.copy() for k, v in state.items()})
            np.testing.assert_array_equal(run(d, seed, mode, arm), log)
    if arm == 'signed-merged' and (RECORDED/f'{seed}-delayed').exists():
        for key, value in load(RECORDED/f'{seed}-delayed'/'state.npz').items():
            assert np.array_equal(value, state[key].reshape(value.shape)), key
        print(seed, 'matches the recorded delayed arm exactly', flush=True)
    return dict(**{m: summary(logs[m]) for m in MODES}, last=summary(logs['train'][-500:]),
                probe=probe(logs['free'], state))


def compare(x):
    """Two-sided exact sign-flip test with a 95% t interval."""
    x = np.asarray(x, float)
    flips = np.array(list(product((-1, 1), repeat=len(x))))@x
    half = 2.201*x.std(ddof=1)/np.sqrt(len(x))  # t quantile for 11 degrees of freedom
    return dict(mean=float(x.mean()), low=float(x.mean()-half), high=float(x.mean()+half),
                positive=int((x > 0).sum()), p=float((abs(flips) >= abs(x.sum())-1e-12).mean()))


if __name__ == '__main__':
    assert len(SEEDS) == 12
    rows = {arm: {str(s): audit(s, arm) for s in SEEDS} for arm in ARMS}

    def get(arm, *keys):
        out = []
        for row in rows[arm].values():
            for key in keys:
                row = row[key]
            out.append(row)
        return np.array(out)

    sm, sa, pm, pa = ARMS
    primary = dict(versus_original=compare(get(pa, 'free', 'net')-get(sm, 'free', 'net')),
                   versus_silence=compare(get(pa, 'free', 'net')-get(pa, 'silent', 'net')))
    small, large = sorted(primary, key=lambda k: primary[k]['p'])
    primary[small]['holm'] = min(1, 2*primary[small]['p'])
    primary[large]['holm'] = max(primary[small]['holm'], primary[large]['p'])
    secondary = {}
    for m in ('net', 'replies'):
        g = {a: get(a, 'free', m) for a in ARMS}
        secondary['aware_'+m] = compare((g[sa]+g[pa]-g[sm]-g[pm])/2)
        secondary['split_'+m] = compare((g[pm]+g[pa]-g[sm]-g[sa])/2)
    for a in ARMS:
        secondary[a+'_versus_silence'] = compare(get(a, 'free', 'net')-get(a, 'silent', 'net'))
        for level in ('help', 'miss'):
            secondary[f'{a}_{level}_minus_neutral'] = compare(get(a, 'probe', level)-get(a, 'probe', 'neutral'))
    means = {a: {m: {k: float(np.mean([r[m][k] for r in rows[a].values()])) for k in rows[a]['40701'][m]
                     if rows[a]['40701'][m][k] is not None} for m in rows[a]['40701']} for a in ARMS}
    result = json.dumps(dict(primary=primary, secondary=secondary, means=means, populations=rows), indent=2)+'\n'
    path = Path('refusal.json')
    if path.exists():
        assert path.read_text() == result
    else:
        path.write_text(result)
    print(json.dumps(dict(primary=primary, secondary=secondary, means=means), indent=1))
