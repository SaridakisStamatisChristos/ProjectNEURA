"""Direct reciprocity with private histories and own-payoff eligibility traces."""
from spontaneous import restore, COST, NEVER, ROOT as SOURCE
from dialogue import request, interpret
from society import N,I,SEEDS,load,draw,listener,harvest
import numpy as np
from pathlib import Path
import sys

ROOT=Path("reciprocity_data")
TRAIN,TEST=8000,1200
ARMS=('delayed','myopic','blind')
MODES=('free','erase','shuffle','silent')
KEYS=('when','who','reply','identity','social','seek')


def resume(seed):
    d=restore(seed)
    d.update(load(SOURCE/f'{seed}-individual'/'state.npz'))
    d.update(last=np.zeros((N,N)),rep=np.zeros((N,N)),
             social=np.zeros((N,2)),seek=np.zeros((N,2)),identity=np.zeros((N,N)))
    for k in KEYS:
        d['trace_'+k]=np.zeros_like(d[k])
    return d


def step(d,r,mode,learning,arm):
    features=np.stack((d['last'],d['rep']),axis=2)
    if arm=='blind':
        features.fill(0)
    # Shuffle past records among peers separately for each observer.
    offset=r.integers(1,N-1,N)
    other=(I[:,None]+1+(I[None,:]-I[:,None]-1+offset[:,None])%(N-1))%N
    read=features
    if mode=='shuffle':
        read=features[I[:,None],other]
    if mode=='erase':
        read=np.zeros_like(features)
    sites=r.permutation(4)
    known=(r.random(N)<.4).astype(int)
    need=(d['reserve']/d['drain']).argmin(1)
    target=sites[need]
    # Draw independently of interventions, including latent unsent messages.
    counts,_,marks=request(d,need,np.random.default_rng(r.integers(2**62)))
    when,gw=draw(d['when'][I,known],r.random(N))
    z=d['who']+np.einsum('ijk,ik->ij',features,d['seek'])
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
    own=read[I,client]
    logits[:,4]+=d['identity'][I,client]+(own*d['social']).sum(1)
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
        # Every gradient is credited only with this agent's net reward.
        reward=win-COST*sent-COST*respond
        delta=reward-d['base'][I,known]
        d['base'][I,known]+=.025*delta
        for key in KEYS:
            d['trace_'+key]*=0 if arm=='myopic' else .90
        d['trace_when'][I,known]+=gw
        d['trace_who']+=gs*sent[:,None]
        d['trace_seek']+=np.einsum('ij,ijk->ik',gs,features)*sent[:,None]
        d['trace_reply'][I,first]+=gr*busy[:,None]
        d['trace_identity'][I,client]+=gr[:,4]*busy
        d['trace_social']+=gr[:,4,None]*busy[:,None]*own
        for key in KEYS:
            d[key]+=.025*delta.reshape((N,)+(1,)*(d[key].ndim-1))*d['trace_'+key]
    previous=d['last'][scout,I].copy()
    oldrep=d['rep'][scout,I].copy()
    # No response includes losing an inbox tie. No privileged refusal labels.
    outcome=2.*answered-1
    d['last'][I,scout]=np.where(sent,outcome,d['last'][I,scout])
    d['rep'][I,scout]+=.25*sent*(outcome-d['rep'][I,scout])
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
        np.where(accepted,reply[scout],NEVER),answered,action,win,priority,msg,previous,oldrep)).astype('f8')



def run(d,seed,mode,arm,learning=False):
    r=np.random.default_rng([seed,81 if learning else 82])
    return np.stack([step(d,r,mode,learning,arm) for _ in range(TRAIN if learning else TEST)])


def experiment(seed,arm):
    assert arm in ARMS
    path=ROOT/f'{seed}-{arm}'
    path.mkdir(parents=True,exist_ok=False)
    d=resume(seed)
    logs={'train':run(d,seed,'free',arm,True)}
    np.savez_compressed(path/'state.npz',**{k:v for k,v in d.items()
        if k not in ('ask','read','S','L','move','site','speak','token')})
    for mode in MODES:
        e={k:v.copy() for k,v in d.items()}
        logs[mode]=run(e,seed,mode,arm)
    np.savez_compressed(path/'logs.npz',**logs)


if __name__=='__main__':
    experiment(int(sys.argv[1]),sys.argv[2])
