"""Post-hoc, early-window signal interventions. Trained policies remain unchanged."""
from pathlib import Path
import argparse,json,time,random,hashlib,sys
import numpy as np
import torch,h5py
from world import DT,N,World,T0
from design import SEEDS,eval_cases
from rollout import Agent,simulate
from frames import load_frames

VARIANTS=('live','hold','R','T','P','RT','RP','TP','RTP')
BEGIN=round(T0/DT)
END=BEGIN+15

class Substitute:
    def __init__(self,agent,variant,clean):
        self.agent=agent
        self.variant=variant
        self.clean=clean
        self.seed=agent.seed
        self.arm=agent.arm

    def reset(self,noise_seed):
        self.agent.reset(noise_seed)
        self.i=0

    def act(self,obs):
        i=self.i
        self.i+=1
        if i==BEGIN-1:self.last=obs[1].copy()
        if BEGIN<=i<END:
            if self.variant=='hold':obs=(obs[0],self.last,obs[2])
            elif self.variant!='live':
                obs=tuple(self.clean[j][i] if tag in self.variant else obs[j]
                          for j,tag in enumerate('RTP'))
        return self.agent.act(obs)

def jobs():
    seq=[(seed,trial) for seed in SEEDS for trial in eval_cases('test') if trial.pulse_N]
    random.Random(429673).shuffle(seq)
    return seq

def run(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    w=World(True)
    tick=time.monotonic()
    simlist=jobs()[args.shard::args.shards]
    agents={}
    try:
        for j,(seed,trial) in enumerate(simlist):
            key=f'C{seed}'
            other=trial.uid[:-1]+'0'
            with np.load(Path('trials/main')/key/(other+'.npz')) as f:
                state=f['state']
                info=json.loads(str(f['meta']))
                assert info['pulse_N']==0 and info['seed']==trial.seed and info['train_seed']==seed
            clean=(*load_frames('C',seed,other),state)
            if seed not in agents:
                agents[seed]=Agent(Path('weights')/key/'step4000.pt',w.cam.gray_background,
                                   device=args.device,use_graph=args.device=='cuda')
            modes=list(args.modes)
            random.Random(seed*1000000+trial.seed).shuffle(modes)
            for mode in modes:
                dest=args.out/mode/key/(trial.uid+'.npz')
                if args.resume and dest.is_file():continue
                dest.parent.mkdir(exist_ok=True,parents=True)
                a=Substitute(agents[seed],mode,clean)
                info,arrays=simulate(w,a,trial)
                assert a.i==N
                info.update(diagnostic=mode,step=4000,variant='window',order=j*args.shards+args.shard)
                tmp=dest.with_suffix('.tmp')
                with tmp.open('wb') as f:np.savez_compressed(f,**arrays,meta=json.dumps(info))
                tmp.replace(dest)
            if j%5==0 or j+1==len(simlist):print(j+1,len(simlist),trial.uid,seed,round(time.monotonic()-tick,1),flush=True)
    finally:
        w.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--out',type=Path,default=Path('trials/window'))
    p.add_argument('--modes',nargs='+',choices=VARIANTS,default=list(VARIANTS))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--resume',action='store_true')
    run(p.parse_args())
