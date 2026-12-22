"""Compare the C simulator with a separate Python version, replay, then analyse."""
import argparse
from itertools import product
import json
from pathlib import Path
import numpy as np
from origin import CONDITIONS, N, OUT, SEEDS, World, history


def softmax(z):
    p = np.exp(z-z.max())
    return p/p.sum()


def reference(seed, days, pool, tied, lr=.5):
    """One village, learning on and copying off, written directly from the rules."""
    r = np.random.default_rng(seed)
    speak_need, speak_site = r.normal(0, .1, (2, N, 4, 8))
    hear_need, hear_site = (speak_need, speak_site) if tied else r.normal(0, .1, (2, N, 4, 8))
    drain, reserve, base = r.uniform(.055, .105, (N, 4)), r.uniform(2, 4, (N, 4)), np.full((N, 2), .4)
    tally = np.zeros((4, 3))
    for t in range(days):
        peer = np.empty(N, int)
        for a in range(0, N, pool):
            o = a+r.permutation(pool)
            peer[o[::2]], peer[o[1::2]] = o[1::2], o[::2]
        site, known, need = r.permutation(4), r.random(N) < .4, (reserve/drain).argmin(1)
        steps, net, right = [[] for _ in range(N)], np.zeros(N), np.zeros(N, bool)
        when = r.integers(0, 5, N)

        def choose(i, table, index, p):
            k = r.choice(len(p), p=p)
            steps[i].append((table, index, (np.arange(len(p)) == k)-p))
            return k
        mark = [choose(i, speak_need, (i, need[i]), softmax(speak_need[i, need[i]])) if when[i] < 4 else None
                for i in range(N)]
        word = [None]*N
        for i in range(N):
            j = peer[i]
            # A zero reply policy picks uniformly among later ticks and never.
            if mark[j] is not None and when[j] < 3 and r.random() < 1-1/(4-when[j]):
                k = choose(i, hear_need, (i, slice(None), mark[j]), softmax(hear_need[i, :, mark[j]]))
                word[i] = choose(i, speak_site, (i, site[k]), softmax(speak_site[i, site[k]]))
        for i in range(N):
            heard = word[peer[i]] if mark[i] is not None else None
            if known[i]:
                right[i] = True
            elif heard is None:
                right[i] = r.random() < .25
            else:
                right[i] = choose(i, hear_site, (i, slice(None), heard), softmax(hear_site[i, :, heard])) == site[need[i]]
                tally[t*4//days, :2] += 1, right[i]
        load = np.zeros(4)
        for i in r.permutation(N):
            if right[i] and load[need[i]] < 3:
                load[need[i]] += 1
                net[i] = 1
        reserve = np.maximum(0, reserve-drain)
        reserve[np.arange(N), need] += net
        for i in range(N):
            net[i] -= .06*((mark[i] is not None)+(word[i] is not None))
            tally[t*4//days, 2] += net[i]/N
            delta = net[i]-base[i, int(known[i])]
            base[i, int(known[i])] += .03*delta
            for table, index, g in steps[i]:
                table[index] += lr*delta*g
    return tally[:, 1]/tally[:, 0], tally[:, 2]/(days/4)


def parity(days=6000, villages=6):
    """Accuracy and payoff curves under the untrained ask and reply policy."""
    for pool, tied in ((2, 1), (2, 0), (16, 1)):
        ref = np.array([reference([7, v], days, pool, tied) for v in range(villages)])
        w = World(7)
        _, c = w.run(days, 8, keep=True, pool=pool, tied=tied, memory=0, rate=0, bins=4)
        got = np.array([c[:, 3]/c[:, 2], c[:, 4]/c[:, 5]])
        gap, se = got-ref.mean(0), ref.std(0, ddof=1)/villages**.5
        print('pool', pool, 'tied', tied, 'C', got.round(3).tolist(), 'Python', ref.mean(0).round(3).tolist())
        assert (abs(gap) < np.maximum(5*se, .02)).all(), (gap, se)


def compare(x):
    """Exact two-sided sign-flip test over 24 populations and a 95% t interval."""
    x = np.asarray(x, float)
    assert len(x) == 24
    signs = np.array(list(product((-1, 1), repeat=12)))
    sums = abs((signs@x[:12])[:, None]+(signs@x[12:])[None])
    half = 2.0687*x.std(ddof=1)/24**.5
    return dict(mean=float(x.mean()), low=float(x.mean()-half), high=float(x.mean()+half),
                positive=int((x > 0).sum()), p=float((sums >= abs(x.sum())-1e-12).mean()))


def understanding(a, b):
    """Chance that agent b recovers a meaning spoken by agent a, over both vocabularies."""
    out = []
    for k in (0, 64):
        x, y = (np.array(v[k:k+32]).reshape(4, 8) for v in (a, b))
        say = np.exp(x-x.max(1, keepdims=True))
        hear = np.exp(y-y.max(0, keepdims=True))
        out.append(((say/say.sum(1, keepdims=True))*(hear/hear.sum(0, keepdims=True))).sum()/4)
    return float(np.mean(out))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parity', action='store_true', help='Only compare the two simulators')
    args = parser.parse_args()
    parity()
    if args.parity:
        raise SystemExit
    rows = json.loads(OUT.read_text())
    jobs = [(s, p, c) for s in SEEDS for p in (2, 16) for c in CONDITIONS]
    assert [(r['seed'], r['pool'], r['condition']) for r in rows] == jobs
    for k in (0, len(rows)//2+7, len(rows)-1):
        assert json.loads(json.dumps(history(jobs[k]))) == rows[k]

    def get(field, name, pool=None):
        return np.array([np.mean([r[field] for r in rows if r['seed'] == s and r['condition'] == name
                                  and pool in (None, r['pool'])]) for s in SEEDS])

    primary = dict(full_minus_silence=compare(get('net', 'full')-get('silent', 'full')))
    for name in ('no_memory', 'separate', 'words_not_copied', 'no_learning'):
        primary['full_minus_'+name] = compare(get('net', 'full')-get('net', name))
    running = 0
    for rank, key in enumerate(sorted(primary, key=lambda k: primary[k]['p'])):
        running = max(running, min(1, (len(primary)-rank)*primary[key]['p']))
        primary[key]['holm'] = running
    cells = {}
    for p, name in product((2, 16), CONDITIONS):
        g = [r for r in rows if r['pool'] == p and r['condition'] == name]
        late = np.array([[np.mean(r[k][-2:]) for k in ('accuracy_curve', 'reply_curve')] for r in g])
        cells[f'{p}-{name}'] = dict(
            versus_silence=compare(get('net', name, p)-get('silent', name, p)),
            garbling=compare(get('garbled', name, p)-get('final', name, p)),
            defection_gain=compare(get('defection_gain', name, p)),
            **{k: float(np.mean([r[k] for r in g if r[k] is not None]))
               for k in ('accuracy', 'replies', 'after_help', 'after_miss', 'garbled_accuracy')},
            language=int((late[:, 0] > .9).sum()), used=int(((late[:, 0] > .9) & (late[:, 1] > .8)).sum()),
            unused=int(((late[:, 0] > .9) & (late[:, 1] < .2)).sum()))
    dialects = {}
    for p in (2, 16):
        words = [r['words'] for r in rows if r['pool'] == p and r['condition'] == 'full']
        same = [understanding(w[i], w[j]) for w in words for i in range(8) for j in range(8) if i != j]
        cross = [understanding(words[a][i], words[b][i]) for a in range(24) for b in range(24) if a != b for i in range(8)]
        dialects[p] = dict(other_village=float(np.mean(same)), other_population=float(np.mean(cross)))
    result = json.dumps(dict(primary=primary, cells=cells, dialects=dialects), indent=1)+'\n'
    path = Path('origin_summary.json')
    if path.exists():
        assert path.read_text() == result
    path.write_text(result)
    print(result)
