"""Recompute rewards, reconstruct frozen inference and check local derivatives."""
import json,sys
from pathlib import Path
import numpy as np
from pilot import batch
from policy import Agent
from controls import ref,run

def encode(x,w):
    tiles=x.reshape(-1,6,2,6,2).astype('f')/255
    a=tiles[:,:,0,:,0]+tiles[:,:,1,:,1]
    b=tiles[:,:,0,:,1]+tiles[:,:,1,:,0]
    return np.tanh(np.hstack(((a+b).reshape(-1,36)/4,(a-b).reshape(-1,36)/2))@w)

def logits(w,x,m,role):
    h=encode(x,w['image'])
    if role=='sender':
        result=[]
        for j in range(3):
            result.append(h@w['out'])
            h=np.tanh(h@w['rec']+w['token'][m[:,j]])
        return np.stack(result,axis=1)
    z=np.zeros((len(m),32),dtype=w['rec'].dtype)
    for t in m.T:z=np.tanh(z@w['rec']+w['token'][t])
    return (h.reshape(len(m),64,32)@z[:,:,None]).squeeze(2)

def derivatives():
    t,tray,x,y=batch(99,1,1,list(range(40)),8)
    rew=np.arange(8)%2
    for role in ['sender','receiver']:
        agent=Agent(role,99)
        agent.w={k:v.astype(float) for k,v in agent.w.items()}
        obs={'image':x} if role=='sender' else {'tray':y,'wire':m}
        action=agent.act(obs,True)
        if role=='sender':m=action
        grad=agent.gradient(rew)
        def objective():
            z=logits(agent.w,x if role=='sender' else y,m,role)
            lp=z-np.logaddexp.reduce(z,axis=-1,keepdims=True)
            selected=np.take_along_axis(lp,action[...,None],axis=-1)
            return (rew@selected.reshape(8,-1).sum(1))/8
        for k,w in agent.w.items():
            for i in np.argsort(abs(grad[k]).ravel())[-5:]:
                v=w.flat[i]
                w.flat[i]=v+1e-5
                hi=objective()
                w.flat[i]=v-1e-5
                lo=objective()
                w.flat[i]=v
                assert abs((hi-lo)/2e-5-grad[k].flat[i])<1e-7

def audit(root,seed):
    targets=json.loads(Path('../NEURA_V/manifest.json').read_text())[str(seed)]['train']
    with np.load(root/f'{seed}.npz') as ar:d=dict(ar)
    weights=lambda name:{k.split('_')[1]:v for k,v in d.items() if k.startswith(name+'_')}
    for phase,mode,n in [(1,'train',50000),(2,'eval',2560)]:
        t=d[mode+'_target']
        tray=d[mode+'_tray']
        wire=d[mode+'_wire']
        assert wire.shape==(n,3) and wire.max()<4 and set(t)==set(targets)
        assert np.all(np.sort(tray,axis=1)==np.arange(64))
        truth=ref(tray,t)
        for k in ([mode] if phase==1 else [mode,'shuffle','constant']):
            assert d[k+'_action'].max()<64
            assert np.array_equal(truth==d[k+'_action'],d[k+'_reward'])
        if phase==1:continue
        for j in range(26):
            sl=slice(100*j,100*j+100)
            m=wire[sl]
            u,v,x,y=batch(seed,2,j,targets,len(m))
            assert np.array_equal(u,t[sl]) and np.array_equal(v,tray[sl])
            assert np.array_equal(logits(weights('sender'),x,m,'sender').argmax(2),m)
            for k,q in [('eval',m),('constant',m*0),('shuffle',np.random.default_rng([seed,88,j]).permutation(m))]:
                pred=logits(weights('receiver'),y,q,'receiver').argmax(1)
                assert np.array_equal(pred,d[k+'_action'][sl]),(seed,j,k)
    counts=np.bincount(wire@[16,4,1],minlength=64)
    return dict(correct={k:int(d[k+'_reward'].sum()) for k in ['eval','shuffle','constant']},
                occupied=int(sum(counts>0)),largest=int(max(counts)),packets=counts.tolist(),
                training_hits_per_5000=d['train_reward'].reshape(10,5000).sum(1).tolist())

if __name__=='__main__':
    run()
    derivatives()
    out={s:audit(Path(sys.argv[1]),s) for s in range(14001,14006)}
    for s,x in out.items():print(s,x['correct'],x['occupied'],x['largest'],x['training_hits_per_5000'])
    text=json.dumps(out,indent=2)+'\n'
    if '--record' in sys.argv:Path('pilot.json').write_text(text)
    else:assert Path('pilot.json').read_text()==text
    print('PASS 35 derivatives, 288400 reward checks and 12800 frozen packets')
