"""Post-discovery confirmatory seed sweep; fixed settings, no seed filtering."""
from experiment import run,R,STEPS
import torch,json
if __name__=='__main__':
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 path=R/'results/runs.json';rows=json.loads(path.read_text());rows=[r for r in rows if r['name'] not in ('C_reward_rep','C_reward_random')]
 for r in rows:r.setdefault('split_mode','modular')
 for name,seeds,split in [('C_reward_rep',[101,103,107,109,113,127,131,137,139,149],'modular'),('C_reward_random',[151,157,163,167,173],'random16')]:
  for seed in seeds:
   r=run(name,3,3,'reward',seed,STEPS,split_mode=split);rows.append(r);path.write_text(json.dumps(rows,indent=2,allow_nan=False));print(name,seed,r['train_accuracy'],r['test_accuracy'],flush=True)
