"""Recompute individual saved controls on CPU from the recorded observations."""
import argparse,json
from pathlib import Path
import h5py,numpy as np,torch
from rollout import Agent
from frames import load_frames

def check_trial(folder,uid):
    pt=Path('weights')/folder.name/'step4000.pt'
    with h5py.File('data/demos.h5') as f:
        ref=f['gray_reference'][:]
    agent=Agent(pt,ref,device='cpu',use_graph=False)
    path=folder/uid
    with np.load(path.with_suffix('.npz')) as a:
        info=json.loads(str(a['meta']))
        agent.reset(info['seed']+agent.seed*1000000)
        if path.with_suffix('.h5').exists():
            with h5py.File(path.with_suffix('.h5')) as f:
                rgb,mono=f['rgb'][:],f['mono'][:]
        else:
            rgb,mono=load_frames(info['arm'],info['train_seed'],uid)
        xs=[agent.act(obs)[0] for obs in zip(rgb,mono,a['state'])]
        err=np.abs(a['action']-np.array(xs))
        return dict(policy=folder.name,uid=uid,max_abs_mm=float(err.max()),mae_mm=float(err.mean()))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('uid',nargs='+')
    p.add_argument('--out',type=Path)
    opt=p.parse_args()
    torch.set_num_threads(1)
    trials=[]
    for uid in opt.uid:
        for d in sorted(opt.root.glob('*')):
            if not (d/(uid+'.npz')).exists():continue
            r=check_trial(d,uid)
            print(r,flush=True)
            trials.append(r)
    assert len(trials)>0
    assert max(v["max_abs_mm"] for v in trials)<.01
    if opt.out:opt.out.write_text(json.dumps(trials,indent=1))
