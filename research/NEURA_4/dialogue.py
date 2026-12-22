"""Continue the society pilot with a learned request channel."""
import json
import sys
import numpy as np
from society import N,I,ROOT,SEEDS,load,draw,listener,harvest
from pathlib import Path

OUT = Path('dialogue_data')
MODES = ('intact','mute_request','shuffle_request','mute_reply','no_recall')
TRAIN, TEST = 15000, 1500


def start(seed):
    d = load(ROOT/str(seed)/'world.npz')
    r = np.random.default_rng([seed,51])
    d.update(ask=r.normal(0,.1,(N,4,9,9)), read=r.normal(0,.1,(N,8,4)),
             episodes=np.zeros((N,64,4),int), clock=np.array(0))
    return d


def request(d,need,r):
    # Previous mark 8 denotes the start. Each active speaker can stop.
    # An independent 20% channel closure after each mark ensures termination
    # almost surely without a fixed message length.
    prev = np.full(N,8)
    active = np.ones(N,bool)
    counts = np.zeros((N,8))
    grad = np.zeros_like(d['ask'])
    transcript = []
    while active.any():
        mark,g = draw(d['ask'][I,need,prev],r.random(N))
        grad[I,need,prev] += active[:,None]*g
        active &= mark!=8
        transcript.append(np.where(active,mark,8))
        counts[I[active],mark[active]] += 1
        active &= r.random(N)>=.2
        prev = mark
    return counts,grad[I,need],np.stack(transcript,1)


def interpret(d,client,x,u,recall):
    # Policy uses mark frequencies and past successful interactions.
    logits = np.einsum('ij,ijk->ik',x,d['read'])
    if recall:
        peer,mark,query,win = d['episodes'].transpose(2,0,1)
        weight = (peer==client[:,None])*win*x[I[:,None],mark]
        np.add.at(logits,(I[:,None],query),.35*weight)
    return draw(logits,u)


def step(d,r,mode,learn):
    sites = r.permutation(4)
    orders = r.random((4,N)).argsort(1)
    choices = np.empty_like(orders)
    choices[np.arange(4)[:,None],orders] = np.roll(orders,1,axis=1)
    scout = choices[0 if r.random()<.25 else d['trust'][I,choices].sum(1).argmax()]
    client = scout.argsort()
    need = (d['reserve']/d['drain']).argmin(1)
    # Isolate variable-length sampling from the world random stream.
    counts,ga,marks = request(d,need,np.random.default_rng(r.integers(2**62)))
    perm = r.permutation(N)
    if mode=='mute_request':
        counts.fill(0)
    if mode=='shuffle_request':
        counts = counts[perm]
    x = counts[client]/counts[client].sum(1,keepdims=True).clip(min=1)
    query,gb = interpret(d,client,x,r.random(N),mode!='no_recall')
    # The scout observes only the site for its own inferred query.
    loc = sites[query]
    code = ((loc*N+client)*4+query)*4+d['history']
    h = np.tanh(d['site'][I,loc]+.35*d['S'][I,code])
    logits = np.einsum('ij,ijk->ik',h,d['speak']).reshape(N,4,9)
    words,_ = draw(logits,r.random((N,4)))
    words[(words!=8).cumprod(1)==0] = 8
    msg = words[scout]
    if mode=='mute_reply':
        msg.fill(8)
    action,_ = listener(d,scout,need,msg,r.random(N))
    target = sites[need]
    priority = r.random(N)
    win = harvest(action,target,priority)
    if learn:
        adv = win-d['baseline']
        d['ask'][I,need] += .065*adv[:,None,None]*ga
        d['read'] += .15*adv[client,None,None]*x[:,:,None]*gb[:,None,:]
        d['baseline'] += .03*adv
    d['episodes'][:,int(d['clock'])%64] = np.column_stack(
        (client,x.argmax(1),query,win[client] & (x.sum(1)>0)))
    d['clock'] += 1
    d['reserve'] = np.maximum(0,d['reserve']-d['drain'])
    d['reserve'][I,need] += win
    d['trust'][I,scout] += .08*(win-d['trust'][I,scout])
    d['history'] = (2*d['history']+win)%4
    d['memory'][:,int(d['days'])%64] = np.column_stack(
        (scout,need,target,msg,action,win,priority.argsort().argsort()))
    d['days'] += 1
    return np.column_stack((scout,need,query[scout],target,action,win,
                            (marks<8).sum(1),marks[:,0],priority.argsort().argsort(),msg)).astype('i4')


def run(d,seed,days,mode='intact',learn=False):
    r = np.random.default_rng([seed,52 if learn else 53])
    return np.stack([step(d,r,mode,learn) for _ in range(days)])


def metrics(log):
    return dict(query=float((log[:,:,1]==log[:,:,2]).mean()),
                site=float((log[:,:,3]==log[:,:,4]).mean()),
                harvest=float(log[:,:,5].mean()),length=float(log[:,:,6].mean()),
                max_length=int(log[:,:,6].max()))


def experiment(seed):
    folder = OUT/str(seed)
    folder.mkdir(parents=True,exist_ok=False)
    d = start(seed)
    train = run(d,seed,TRAIN,learn=True)
    np.savez_compressed(folder/'learned.npz',**{k:v for k,v in d.items()
                        if k not in ('S','L','site','token','speak','move')})
    logs = dict(train=train)
    for mode in MODES:
        logs[mode] = run({k:v.copy() for k,v in d.items()},seed,TEST,mode)
    np.savez_compressed(folder/'logs.npz',**logs)
    print(seed,{m:metrics(v) for m,v in logs.items()})


if __name__=='__main__':
    experiment(int(sys.argv[1]))
