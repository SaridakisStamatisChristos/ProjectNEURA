"""Exploratory low-reserve and cross-population tests after the primary run."""
from pathlib import Path
import json
import numpy as np
from society import ROOT,SEEDS,I,load,run,metrics,listener


def probe(seed):
    uniforms = np.random.default_rng([seed,91]).random((2000,16))
    folder = ROOT/str(seed)
    d = load(folder/'world.npz')
    out = {}
    for mode in ('intact','silent','scrambled'):
        copy = {k:v.copy() for k,v in d.items()}
        copy['reserve'].fill(1)
        log = run(copy,np.random.default_rng([seed,90]),500,mode)
        out['low_'+mode] = metrics(log)['depleted']
    # Replay received packets from intact days with the same prior successes.
    received = load(folder/'tests.npz')['intact']
    rows = received.reshape(-1,13)
    table = np.zeros((4,9),int)
    np.add.at(table,(rows[:,2],rows[:,3]),1)
    out['first_symbol_by_site'] = table.tolist()
    out['frequent_packets'] = []
    for site in range(4):
        msg,n = np.unique(rows[rows[:,2]==site,3:7],axis=0,return_counts=True)
        out['frequent_packets'].append(dict(packet=msg[n.argmax()].tolist(),count=int(n.max()),
                                            total=int(n.sum())))
    history = np.vstack((d['history'],received[:-1,:,8]))
    for other in SEEDS:
        agent = d if other==seed else load(ROOT/str(other)/'world.npz')
        for variant in (('full','first','reverse') if other==seed else ('full',)):
            wins = []
            for t,day in enumerate(received):
                msg = day[:,3:7].copy()
                if variant=='first':
                    msg[:,1:] = 8
                if variant=='reverse':
                    length = (msg<8).sum(1)
                    j = length[:,None]-1-np.arange(4)
                    msg = np.where(j>=0,np.take_along_axis(msg,j,axis=1),8)
                agent['history'] = history[t]
                a,_ = listener(agent,day[:,0].astype(int),day[:,1].astype(int),msg,uniforms[t])
                wins.append(a==day[:,2])
            out[f'{other}_{variant}'] = float(np.mean(wins))
    return out


if __name__=='__main__':
    data = {}
    for seed in SEEDS:
        data[seed] = probe(seed)
    for k in ('full','first','reverse'):
        print(k,np.mean([v[f'{s}_{k}'] for s,v in data.items()]))
    print('cross',np.mean([v[f'{s}_full'] for i,v in data.items() for s in SEEDS if i!=s]))
    for k in ('intact','silent','scrambled'):
        print(k,np.mean([v['low_'+k] for v in data.values()]))
    print(data[40701])
    path = Path('society_probes.json')
    content = json.dumps(data,indent=2)+'\n'
    if path.exists():
        assert path.read_text()==content
    else:
        path.write_text(content)
