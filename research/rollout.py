"""Closed-loop evaluation. The controller receives only pixels and measured x,z,opening."""
from collections import deque
from dataclasses import asdict, replace
import hashlib, json, time, random, argparse
from pathlib import Path
import numpy as np
import torch
from design import eval_cases, SEEDS, ARMS
from world import World, Trial, DT, H, W, S, N
from policy import load, HIST, HORIZON, preprocess, DDIM

class Agent:
    """Sampler with fixed input signature; optionally replay operations by CUDA graph."""
    def __init__(self,pt,reference,device='cuda',draws=4,use_graph=True):
        self.model,self.arm,self.seed=load(pt,device)
        self.device=device
        self.draws=draws
        self.ref=torch.tensor(reference,device=device)
        self.inputs=[torch.zeros(sz,dtype=dtype,device=device) for sz,dtype in (
            ((HIST,H,W,3),torch.uint8),((HIST,2,S,S),torch.uint8),
            ((HIST,3),torch.float32),((draws,HORIZON,3),torch.float32))]
        self.graph=None
        if use_graph and device=='cuda':
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream),torch.inference_mode():
                for _ in range(4): self._sample()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.inference_mode(),torch.cuda.graph(self.graph):
                self.out=self._sample()

    def _sample(self):
        r,m,state,noise=self.inputs
        rgb,mono=preprocess(r,m,self.ref)
        if self.arm=='A':mono.zero_()
        z=[x.unsqueeze(0).expand(self.draws,*x.shape) for x in (rgb,mono,state)]
        return self.model.sample(*z,noise).mean(0)

    def reset(self,noise_seed):
        self.history=deque(maxlen=HIST)
        self.rng=np.random.default_rng(noise_seed)
        self.previous=None

    @torch.inference_mode()
    def propose(self,obs):
        if not self.history:
            for _ in range(HIST-1):self.history.append(obs)
        self.history.append(obs)
        arrays=[np.stack(xs) for xs in zip(*self.history)]
        arrays.append(self.rng.standard_normal((self.draws,HORIZON,3),dtype=np.float32))
        for dst,src in zip(self.inputs,arrays):
            dst.copy_(torch.from_numpy(src),non_blocking=True)
        if self.graph:
            self.graph.replay()
            plan=self.out
        else:
            plan=self._sample()
        return plan.cpu().numpy().copy()

    def act(self,obs):
        plan=self.propose(obs)
        if self.previous is None:self.previous=obs[2].copy()
        # Same travel/velocity envelope across arms. No scheduled grasp or release.
        prev=self.previous
        limited=np.clip(plan[0],prev-[3.7,3.7,2.6],prev+[3.7,3.7,2.6])
        self.previous=np.clip(limited,[-10.,0.,24.],[90.,50.,48.])
        return self.previous,plan

def simulate(w,agent,case,save_images=False,diagnostic='normal'):
    w.reset(case)
    agent.reset(case.seed+agent.seed*1000000)
    states=[]; targets=[]; plans=[]; images=[]; hold=None
    for step in range(N):
        rgb,mono=w.images()
        if save_images:images.append((rgb,mono))
        # Diagnostic interventions are never used for fitting or primary evaluation.
        if diagnostic=='freeze':
            if step==int(round(case.onset/DT))-1:hold=mono.copy()
            if hold is not None:mono=hold
        elif diagnostic=='blind':mono=np.stack([w.cam.gray_background]*2)
        state=w.proprio()
        a,plan=agent.act((rgb,mono,state))
        states.append(state)
        plans.append(plan)
        targets.append(a)
        w.advance(a)
    targets=np.array(targets)
    cut=round(case.onset/DT)
    obs=targets[cut-5:cut,2].mean()
    post=targets[cut:cut+15,2]
    shift=np.where(post<obs-.6)[0]
    metrics=dict(**asdict(case),arm=agent.arm,train_seed=agent.seed,diagnostic=diagnostic,**w.metrics(),
                 pre_cmd=float(obs),peak_tighten=float(obs-post.min()),
                 response_ms=float(20*(shift[0]+1)) if len(shift) else None,
                 end_gap=float(targets[-1,2]),final_x=float(states[-1][0]))
    data=dict(state=np.array(states),action=targets,truth=np.array(w.mark),
              plan=np.array(plans,dtype='f'))
    if save_images:
        rgb,mono=zip(*images)
        data.update(rgb=np.stack(rgb),mono=np.stack(mono))
    return metrics,data

def run(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    start=time.monotonic()
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    w=World(True)
    try:
        trials=eval_cases(args.split,args.reps)
        if args.variant!='main':
            trials=[v for v in trials if v.pulse_N>0]
            variants={'early':(.78,1.05),'late':(1.18,1.05),'mild':(.94,.75),'hard':(.94,1.35)}
            if args.variant in variants:
                onset,peak=variants[args.variant]
                trials=[replace(v,onset=onset,pulse_N=peak) for v in trials]
        jobs=[(seed,arm,spec) for seed in args.seeds for arm in args.arms for spec in trials]
        random.Random(5281).shuffle(jobs)
        jobs=jobs[args.shard::args.shards]
        agents={}
        results=[]
        for k,(seed,arm,spec) in enumerate(jobs):
            code=f'{arm}{seed}_{spec.uid}'
            folder=out/f'{arm}{seed}'
            folder.mkdir(exist_ok=True)
            target=folder/(spec.uid+'.npz')
            if args.resume and target.exists():continue
            if (seed,arm) not in agents:
                pt=args.weights/f'{arm}{seed}'/f'step{args.step}.pt'
                agents[seed,arm]=Agent(pt,w.cam.gray_background,args.device,args.draws,not args.no_graph)
            agent=agents[seed,arm]
            assert agent.arm==arm and agent.seed==seed
            info,record=simulate(w,agent,spec,args.images,args.diagnostic)
            info['step']=args.step
            info['variant']=args.variant
            info['order']=k*args.shards+args.shard
            results.append(info)
            if args.images:
                import h5py
                with h5py.File(folder/(spec.uid+'.h5'),'w') as f:
                    for name in ('rgb','mono'):
                        f.create_dataset(name,data=record.pop(name),compression='gzip',compression_opts=1)
            tmp=target.with_suffix('.partial')
            with tmp.open('wb') as f:
                np.savez_compressed(f,**record,meta=json.dumps(info))
            tmp.rename(target)
            if k%10==0 or k+1==len(jobs):
                print(k+1,'/',len(jobs),round(time.monotonic()-start,1),code,round(info['max_lift'],1),
                      info['success'],round(info['xy_error'],1),flush=True)
        for arm in args.arms:
            for cond in (False,True):
                rows=[r for r in results if r['arm']==arm and (r['pulse_N']>0)==cond]
                if rows:print(arm,cond,len(rows),{k:round(float(np.mean([r[k] for r in rows])),3) for k in
                         ['lifted','preheld','drop','success','recovered','pre_cmd','peak_tighten','final_x']},flush=True)
    finally:
        w.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    p.add_argument('--arms',nargs='+',choices=list(ARMS),default=list(ARMS))
    p.add_argument('--weights',type=Path,default=Path('weights'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--step',type=int,default=4000)
    p.add_argument('--reps',type=int)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--draws',type=int,default=4)
    p.add_argument('--images',action='store_true')
    p.add_argument('--no-graph',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--variant',choices=['main','early','late','mild','hard','pulse'],default='main')
    p.add_argument('--diagnostic',choices=['normal','blind','freeze'],default='normal')
    run(p.parse_args())
