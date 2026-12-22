"""Optional, timed contact with independent daily outboxes and inboxes."""
from dialogue import start, request, interpret, OUT
from society import N,I,SEEDS,load,draw,listener,harvest
import numpy as np
from pathlib import Path
import sys

ROOT=Path("contact_data")
TRAIN,TEST=6000,1000
MODES=('free','silent','random','forced','mute','initial')
COST=.06
NEVER=4
POLICY=('when','who','reply','base','helpbase')


def restore(seed):
    d=start(seed)
    d.update(load(OUT/str(seed)/'learned.npz'))
    d.update(when=np.zeros((N,2,5)),who=np.zeros((N,N)),
             reply=np.zeros((N,4,5)),base=np.full((N,2),.4),
             helpbase=np.full((N,4),.3))
    return d


def step(d,r,mode,learning,shared):
    sites=r.permutation(4)
    known=(r.random(N)<.4).astype(int)
    need=(d['reserve']/d['drain']).argmin(1)
    target=sites[need]
    # Draw independently of interventions, including latent unsent messages.
    counts,_,marks=request(d,need,np.random.default_rng(r.integers(2**62)))
    when,gw=draw(d['when'][I,known],r.random(N))
    z=d['who'].copy()
    z[I,I]=-np.inf
    scout,gs=draw(z,r.random(N))
    uniform=r.integers(0,N-1,N)
    uniform+=uniform>=I
    if mode=='random':
        scout=uniform
    if mode=='forced':
        when.fill(0)
    if mode=='silent':
        when.fill(NEVER)
    sent=(when<NEVER)&(marks[:,0]!=8)
    # First arrival enters the inbox. Simultaneous arrivals use random priority.
    arrival=np.where((I[:,None]==scout)&sent,when+r.random(N),np.inf)
    client=arrival.argmin(1)
    busy=np.isfinite(arrival.min(1))
    first=np.where(busy,when[client],0)
    # A reply may be scheduled on any later tick through tick 3 or declined.
    logits=d['reply'][I,first].copy()
    logits[np.arange(5)<=first[:,None]]=-np.inf
    reply,gr=draw(logits,r.random(N))
    if mode=='forced':
        reply.fill(1)
    respond=busy&(reply<NEVER)
    x=counts[client]*busy[:,None]
    x=x/x.sum(1,keepdims=True).clip(min=1)
    query,_=interpret(d,client,x,r.random(N),True)
    loc=sites[query]
    code=((loc*N+client)*4+query)*4+d['history']
    h=np.tanh(d['site'][I,loc]+.35*d['S'][I,code])
    words,_=draw(np.einsum('ij,ijk->ik',h,d['speak']).reshape(N,4,9),r.random((N,4)))
    words[(words!=8).cumprod(1)==0]=8
    accepted=sent&(client[scout]==I)
    answered=accepted&respond[scout]&(words[scout,0]!=8)
    msg=words[scout].copy()
    msg[~answered]=8
    if mode=='mute':
        msg.fill(8)
    action,_=listener(d,scout,need,msg,r.random(N))
    action=np.where(known,target,action)
    priority=r.permutation(N)
    win=harvest(action,target,priority)
    if learning:
        a=win-COST*sent-d['base'][I,known]
        d['when'][I,known]+=.075*a[:,None]*gw
        d['who']+=.12*(sent*a)[:,None]*gs
        d['base'][I,known]+=.03*a
        # The cooperative scout gets its selected client's actual outcome
        # even if it declines. The individual scout gets its own outcome.
        b=busy*((win[client] if shared else win)-COST*respond-d['helpbase'][I,first])
        d['reply'][I,first]+=.075*b[:,None]*gr
        d['helpbase'][I,first]+=.03*b
    d['episodes'][:,int(d['clock'])%64]=np.column_stack(
        (client,x.argmax(1),query,busy&respond&win[client]&(words[:,0]!=8)))
    d['clock']+=1
    d['reserve']=np.maximum(0,d['reserve']-d['drain'])
    d['reserve'][I,need]+=win
    d['trust'][I,scout]+=.08*sent*(win-d['trust'][I,scout])
    d['history']=(2*d['history']+win)%4
    d['memory'][:,int(d['days'])%64]=np.column_stack(
        (np.where(sent,scout,-1),need,target,msg,action,win,priority))
    d['days']+=1
    return np.column_stack((known,need,target,when,scout,marks[:,0],sent,accepted,
        np.where(accepted,reply[scout],NEVER),answered,action,win,priority,msg)).astype('u1')


def run(d,seed,mode,shared,learning=False):
    r=np.random.default_rng([seed,71 if learning else 72])
    return np.stack([step(d,r,mode,learning,shared) for _ in range(TRAIN if learning else TEST)])


def experiment(seed,arm):
    path=ROOT/f'{seed}-{arm}'
    path.mkdir(parents=True,exist_ok=False)
    d=restore(seed)
    shared=arm=='shared'
    logs={'train':run(d,seed,'free',shared,True)}
    np.savez_compressed(path/'state.npz',**{k:v for k,v in d.items()
        if k not in ('ask','read','S','L','move','site','speak','token')})
    for mode in MODES:
        e={k:v.copy() for k,v in d.items()}
        if mode=='initial':
            for key in POLICY[:3]:
                e[key].fill(0)
        logs[mode]=run(e,seed,mode,shared)
    np.savez_compressed(path/'logs.npz',**logs)


if __name__=='__main__':
    experiment(int(sys.argv[1]),sys.argv[2])
