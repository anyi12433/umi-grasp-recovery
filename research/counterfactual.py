"""Replay each C clean trial's actual commands against the matched pulse (no replanning)."""
import argparse,json,time
import multiprocessing as mp
from dataclasses import asdict
from pathlib import Path
import numpy as np
from design import SEEDS,eval_cases
from world import World,Trial

def init():
    global sim
    sim=World()

def each(item):
    root,out,seed,trial=item
    code=f'C{seed}'
    src=root/code/(trial.uid[:-1]+'0.npz')
    with np.load(src) as f:
        action=f['action']
        clean=json.loads(str(f['meta']))
    assert clean['pulse_N']==0 and clean['seed']==trial.seed
    sim.reset(trial)
    for a in action:sim.advance(a)
    metrics=dict(**asdict(trial),arm='C',train_seed=seed,diagnostic='clean_commands',
                 variant='pulse',**sim.metrics())
    dest=out/code/(trial.uid+'.npz')
    np.savez_compressed(dest,meta=json.dumps(metrics),action=action,truth=np.asarray(sim.mark))
    return metrics['recovered']

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('trials/main'))
    p.add_argument('--out',type=Path,default=Path('trials/open'))
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    p.add_argument('--split',default='test')
    args=p.parse_args()
    jobs=[]
    for seed in args.seeds:
        (args.out/f'C{seed}').mkdir(exist_ok=True,parents=True)
        jobs.extend((args.root,args.out,seed,v) for v in eval_cases(args.split) if v.pulse_N)
    t=time.monotonic()
    with mp.get_context('spawn').Pool(args.workers,initializer=init) as pool:
        counts=list(pool.imap(each,jobs,chunksize=5))
    print(f'{len(jobs)} clean-to-pulse command replays, {sum(counts)} completions, {time.monotonic()-t:.1f} s')
