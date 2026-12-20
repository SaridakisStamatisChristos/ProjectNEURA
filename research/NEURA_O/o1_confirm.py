"""Run frozen O1 implementations on prospective disjoint seeds."""
import argparse,json,sys
from pathlib import Path
import o1_predict as primary
import o1_capacity as capacity

def main():
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--arm-group',choices=('primary','capacity'),required=True);a=p.parse_args();cfg=json.loads(a.protocol.read_text());seeds=tuple(cfg['seeds']);assert seeds==tuple(range(7111,7131)) and not set(seeds)&set(primary.SEEDS)
    primary.SEEDS=seeds
    if a.arm_group=='capacity':primary.ARMS=('opaque','raw','supervised');primary.fit=capacity.fit
    assert list(primary.ARMS)==cfg['arms'][a.arm_group]
    sys.argv=[sys.argv[0],'--data',str(a.data),'--out',str(a.out)];primary.main()
if __name__=='__main__':main()
