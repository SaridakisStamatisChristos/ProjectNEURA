"""CPU-only online resource game. One independent network pair per citizen."""
from pathlib import Path
import argparse
import json
import numpy as np

N, H = 16, 256
I = np.arange(N)
J = np.arange(4)
ROOT = Path('society_data')
SEEDS = (40701,40702,40703)
TRAIN, TEST = 12000, 2000
MODES = ('intact','silent','scrambled','uniform')


def fresh(seed):
    r = np.random.default_rng(seed)
    def init(*shape, sd=.08):
        return r.normal(0,sd,(N,*shape)).astype('f')
    return dict(S=init(1024,H), L=init(1024,H), site=init(4,H,sd=.2),
                token=init(4,8,H,sd=.15), speak=init(H,36,sd=.035),
                move=init(H,4,sd=.035), reserve=r.uniform(2,4,(N,4)),
                drain=r.uniform(.055,.105,(N,4)), trust=np.full((N,N),.5),
                history=np.zeros(N,int), baseline=np.full(N,.2),
                memory=np.zeros((N,64,10),'i2'), days=np.array(0))


def draw(z,u):
    p = np.exp(z-z.max(-1,keepdims=True))
    p /= p.sum(-1,keepdims=True)
    choice = (p.cumsum(-1)<u[...,None]).sum(-1).clip(max=p.shape[-1]-1)
    grad = -p
    np.put_along_axis(grad,choice[...,None],np.take_along_axis(grad,choice[...,None],-1)+1,-1)
    return choice,grad


def listener(d,scout,need,msg,u):
    # The first symbol selects a contextual embedding. All symbols contribute.
    valid = msg<8
    code = ((scout*4+need)*8+msg[:,0]%8)*2+(d['history']%2)
    emb = d['token'][I[:,None],J,msg%8]*valid[:,:,None]
    h = np.tanh(.35*d['L'][I,code]*valid[:,:1]+emb.sum(1))
    z = np.einsum('ij,ijk->ik',h,d['move'])
    a,g = draw(z,u)
    return a,(code,h,g)


def reinforce(d,head,h,grad,adv):
    grad = grad.astype('f')*adv.astype('f')[:,None]
    dh = np.einsum('ijk,ik->ij',d[head],grad)*(1-h*h)
    d[head] += .045*h[:,:,None]*grad[:,None,:]
    return .045*dh


def harvest(action,target,priority):
    ok = action==target
    ahead = (target[:,None]==target)&ok[None,:]&(priority[:,None]>priority)
    return ok & (ahead.sum(1)<3)


def step(d,r,mode,learning):
    # Draw every exogenous variable before branching on the intervention.
    sites = r.permutation(4)
    orders = r.random((4,N)).argsort(1)
    candidates = np.empty_like(orders)
    candidates[np.arange(4)[:,None],orders] = np.roll(orders,1,axis=1)
    explore = r.random()
    talk_u,move_u = r.random((N,4)),r.random(N)
    perm,priority = r.permutation(N),r.random(N)
    best = d['trust'][I,candidates].sum(1).argmax()
    scout = candidates[0 if mode=='uniform' or explore<.25 else best]
    client = scout.argsort()
    need = (d['reserve']/d['drain']).argmin(1)
    target = sites[need]
    loc = target[client]
    code = ((loc*N+client)*4+need[client])*4+d['history']
    h = np.tanh(d['site'][I,loc]+.35*d['S'][I,code])
    logits = np.einsum('ij,ijk->ik',h,d['speak']).reshape(N,4,9)
    words,g = draw(logits,talk_u)
    live = (words!=8).cumprod(1).astype(bool)
    words[~live] = 8
    normal = words[scout]
    messages = {'intact':normal,'uniform':normal,'silent':np.full_like(normal,8),
                'scrambled':normal[perm]}
    msg = messages[mode]
    action,(key,h2,g2) = listener(d,scout,need,msg,move_u)
    win = harvest(action,target,priority)
    counter = []
    if not learning and mode=='intact':
        for alt in ('silent','scrambled'):
            a,_ = listener(d,scout,need,messages[alt],move_u)
            counter.append(harvest(a,target,priority))
    if learning:
        advantage = win-d['baseline']
        # The stop decision earns credit. Decisions after it do not.
        g[:,1:] *= live[:,:-1,None]
        dh = reinforce(d,'speak',h,g.reshape(N,36),advantage[client])
        d['site'][I,loc] += dh
        d['S'][I,code] += .35*dh
        dl = reinforce(d,'move',h2,g2,advantage)
        d['L'][I,key] += .35*dl*(msg[:,:1]<8)
        d['token'][I[:,None],J,msg%8] += dl[:,None,:]*(msg<8)[:,:,None]
        d['baseline'] += .03*advantage
    d['reserve'] = np.maximum(0,d['reserve']-d['drain'])
    d['reserve'][I,need] += win
    d['trust'][I,scout] += .08*(win-d['trust'][I,scout])
    record = np.column_stack((scout,need,target,msg,action,win,priority.argsort().argsort()))
    d['memory'][:,int(d['days'])%64] = record
    d['days'] += 1
    d['history'] = (2*d['history']+win)%4
    empty = (d['reserve']==0).any(1)
    return np.column_stack((record,empty,*counter)).astype('u1')


def run(d,r,days,mode='intact',learning=False):
    return np.stack([step(d,r,mode,learning) for _ in range(days)])


def metrics(log):
    return dict(harvest=float(log[:,:,8].mean()),correct=float((log[:,:,7]==log[:,:,2]).mean()),
                depleted=float(log[:,:,10].mean()),length=float((log[:,:,3:7]<8).sum(2).mean()),
                per_agent=log[:,:,8].mean(0).tolist())


def evaluate(checkpoint,seed):
    stats = {}
    logs = {}
    for mode in MODES:
        d = {k:v.copy() for k,v in checkpoint.items()}
        logs[mode] = run(d,np.random.default_rng([seed,2]),TEST,mode)
        stats[mode] = metrics(logs[mode])
    stats['same_state'] = dict(zip(('silent','scrambled'),logs['intact'][:,:,11:].mean((0,1)).tolist()))
    return stats,logs


def load(path):
    with np.load(path,allow_pickle=False) as archive:
        return {k:archive[k] for k in archive.files}


def experiment(seed,replay=False):
    folder = ROOT/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    if not replay:
        if (folder/'world.npz').exists():
            raise FileExistsError('Saved world exists. Use --replay or train in a fresh directory.')
        d = fresh(seed)
        r = np.random.default_rng([seed,1])
        log = run(d,r,TRAIN,learning=True)
        np.savez_compressed(folder/'world.npz',**d)
        np.save(folder/'train.npy',log)
    checkpoint = load(folder/'world.npz')
    log = np.load(folder/'train.npy')
    stats,logs = evaluate(checkpoint,seed)
    if replay:
        archived = load(folder/'tests.npz')
        for k,v in logs.items():
            np.testing.assert_array_equal(v,archived[k])
    else:
        np.savez_compressed(folder/'tests.npz',**logs)
    stats.update(first=metrics(log[:1000]),last=metrics(log[-1000:]))
    path = folder/'scores.json'
    content = json.dumps(stats,indent=2)+'\n'
    if replay:
        assert path.read_text()==content
    else:
        path.write_text(content)
    print(seed,{k:round(v['harvest'],4) for k,v in stats.items() if 'harvest' in v},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,choices=SEEDS)
    parser.add_argument('--replay',action='store_true')
    args = parser.parse_args()
    for seed in ([args.seed] if args.seed else SEEDS):
        experiment(seed,args.replay)
