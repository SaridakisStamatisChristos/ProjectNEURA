"""Merge bounded analysis summaries and recalculate event counts. Never retrains."""
from pathlib import Path
import json,sys,platform
import numpy as np
import torch,scipy,matplotlib
R=Path(__file__).parent
load=lambda name:json.loads((R/'results'/f'{name}.json').read_text())
def save(name,v):(R/'results'/f'{name}.json').write_text(json.dumps(v,indent=2,allow_nan=False))
files={}
for p in sorted((R/'logs').glob('*.npz')):
 with np.load(p) as d:
  for k in d.files:
   if k=='events' or k.endswith('_events'):files[f'{p.name}:{k}']=int(np.prod(d[k].shape[:-1]))
total=sum(files.values());free_rows=sum(v for k,v in files.items() if k.startswith('free_'))
events=dict(stored_event_rows=total,individual_trajectory_event_records_including_both_free_arms=total+free_rows,supervised_distinct_teaching_exposures=56*4*24,scope='Replay rows are repeated computations, not independent samples. Free paired rows contain two trajectories. No evaluation events counted here.',by_array=files);save('event_counts',events)
save('environment',dict(python=sys.version,platform=platform.platform(),machine=platform.machine(),torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,torch_device='cpu',thread_count='1 for PyTorch trainers, BLAS configured in NumPy scripts',runtime='local container; same common host for both implementations'))
s=load('summary');dv=load('dialogue_verification');extra=load('verification_extra');matched=load('matched');v=load('verification');assert not (dv['failures'] or extra['failures'] or v['failures']);s.update(dialogue={str(Q):{mode:float(np.mean([r['test'] for r in load(f'dialogue_q{Q}') if r['mode']==mode])) for mode in ['actual','constant','swapped','random_answer']} for Q in (1,2,4)},dialogue_verification=dv,verification_extra=extra,event_counts=events,verification_accounting=dict(local_array_checks=sum(r['checks'] for r in matched),finite_difference_checks=sum(r['finite_difference_checks'] for r in matched),replay_and_history_checks=v['total'],dialogue_checks=dv['checks'],supplemental_checks=extra['total'],total_passing_check_invocations=sum(r['checks']+r['finite_difference_checks'] for r in matched)+v['total']+dv['checks']+extra['total'],qualification='Local and same-host checks; free-running equivalence failed; not external certification.'));save('summary',s)
print(json.dumps(s['verification_accounting'],indent=2));print('event rows',total)
