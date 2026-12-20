import argparse, json, math
from pathlib import Path
import numpy as np

def sign_p(x):
    pos=int(np.sum(x>0));neg=int(np.sum(x<0));n=pos+neg
    return (sum(math.comb(n,k) for k in range(pos,n+1))/2**n if n else 1.),pos,neg,int(np.sum(x==0))
def main():
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();cfg=json.loads(a.protocol.read_text());r=np.load(a.out/'raw.npz',allow_pickle=False);s=json.loads((a.out/'summary.json').read_text());ctx=r['ctx'];N=len(ctx);assert ctx.shape==(1408,15) and np.isfinite(ctx).all();max_err=0.;rows=0;token_checks=0
    def dense(x,pre):
        return x.astype(np.float64)@r[pre+'.weight'].astype(np.float64).T+r[pre+'.bias'].astype(np.float64)
    def network(x,pre):
        return dense(np.tanh(dense(x,pre+'_0')),pre+'_2')
    for seed in cfg['seeds']:
        shuffle=r[f'{seed}_wire_shuffle']
        for arm in cfg['arms']:
            pre=f'{seed}_{arm}_';x=r[pre+'features'];assert x.shape==(N,2,9)
            if seed==cfg['seeds'][0] and arm in ('learned','pixels'):assert bool(r[pre+'poison_pass'])
            for view in range(2):
                vpre=pre+f'v{view}_';t=r[vpre+'tokens'];pred=network(x[:,view],pre+'sender').reshape(N,3,16).argmax(-1) if arm!='silent' else np.zeros((N,3),int)
                assert np.array_equal(t,pred),(seed,arm,view,'token mismatch')
                token_checks+=t.size
                for name,wire in [('',t),('shuffle_',t[shuffle[view]])]:
                    onehot=np.eye(16)[wire].reshape(N,48);z=network(np.concatenate((onehot,ctx),1),pre+'receiver');actual=np.concatenate((r[vpre+name+'pred'],r[vpre+name+'aff_logits']),1);err=float(np.max(np.abs(actual-z)));max_err=max(max_err,err);assert err<=1e-5,(seed,arm,view,name,err);rows+=N
    split='combined';seeds=cfg['seeds'];stats={}
    def metric(arm,view,k):return np.array([s['per_seed'][str(seed)][arm][str(view)][split]['main'][k] for seed in seeds])
    rng=np.random.default_rng(7299)
    def add(name,x,median_pass):
        pv,pos,neg,tie=sign_p(x);means=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(1);stats[name]=dict(seed_margins=x.tolist(),mean_margin=float(x.mean()),ci95=np.quantile(means,[.025,.975]).tolist(),positive=pos,negative=neg,ties=tie,sign_p=pv,original_median_criterion=bool(median_pass))
    for arm,view,controls in [('learned',0,['silent']),('pixels',1,['silent','shuffled_pixels'])]:
        for control in controls:
            for k in ('mse','reference','affordance'):
                x=metric(arm,view,k);y=metric(control,view,k)
                if k=='mse':margin=.9*y-x;mp=np.median(x)<=.9*np.median(y)
                else:margin=x-y-.05;mp=np.median(x)>=np.median(y)+.05
                add(f'{arm}:{control}:{k}',margin,mp)
    agreement=np.array([s['per_seed'][str(seed)]['pixels']['cross_view'][split] for seed in seeds]);add('pixels:agreement',agreement-.8,np.median(agreement)>=.8);assert len(stats)==10
    last=0.
    for i,k in enumerate(sorted(stats,key=lambda k:stats[k]['sign_p'])):
        z=stats[k];last=max(last,min(1.,(len(stats)-i)*z['sign_p']));z['holm_p']=last;z['supported']=bool(z['original_median_criterion'] and z['ci95'][0]>0 and last<.05)
    result=dict(model_replay='PASS',metric_replay=s['metric_replay'],model_runs=s['models'],arrays=s['arrays'],exact_symbol_checks=token_checks,receiver_rows=rows,max_abs_receiver_error=max_err,poison_checks=2,median_combined=s['median_combined'],contrasts=stats,learned_supported=all(v['supported'] for k,v in stats.items() if k.startswith('learned:')),pixels_supported=all(v['supported'] for k,v in stats.items() if k.startswith('pixels:')),scope='Joint straight-through optimization, shared context, same frozen world; no external provider independence.')
    (a.out/'confirmation_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='contrasts'},indent=2))
if __name__=='__main__':main()
