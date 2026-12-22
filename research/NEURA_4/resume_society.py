"""Continue a saved population with a new random stream in a fresh directory."""
import argparse
from pathlib import Path
import json
import numpy as np
from society import load,run,metrics


def resume(source,destination,days,stream):
    if days<=0 or stream<0:
        raise ValueError('Specify positive days and a nonnegative stream')
    world = load(source/'world.npz')
    destination.mkdir(parents=True,exist_ok=False)
    start = int(world['days'])
    r = np.random.default_rng([stream,start,407])
    log = run(world,r,days,learning=True)
    np.savez_compressed(destination/'world.npz',**world)
    np.save(destination/'train.npy',log)
    summary = dict(start=start,days=days,stream=stream,metrics=metrics(log))
    (destination/'resume.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--days',type=int,default=1000)
    parser.add_argument('--stream',type=int,default=1)
    args = parser.parse_args()
    resume(**vars(args))
