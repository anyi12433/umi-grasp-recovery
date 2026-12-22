"""GPU-resident matched demonstration sampler. One optimization budget per arm."""
import argparse, hashlib,json,math,time,random,os,copy
from pathlib import Path
import numpy as np
import h5py
import torch
from policy import Policy,HIST,HORIZON,STEPS,preprocess

def bank(folder,device):
    manifest=json.loads((folder/'manifest.json').read_text())
    names=sorted(r['uid'] for r in manifest)
    assert len(set(names))==140
    with h5py.File(folder/'demos.h5','r') as f:
        gray=torch.tensor(f['gray_reference'][:],device=device)
        rgb=[];mono=[];state=[];act=[]
        for name in names:
            g=f[name]
            # Do not access truth, metadata or object IDs as model inputs.
            a,b=preprocess(torch.as_tensor(g['rgb'][:],device=device),
                           torch.as_tensor(g['mono'][:],device=device),gray)
            rgb.append(a);mono.append(b)
            state.append(g['state'][:]);act.append(g['action'][:])
    b=(torch.stack(rgb),torch.stack(mono),torch.as_tensor(np.array(state),dtype=torch.float32,device=device),
       torch.as_tensor(np.array(act),dtype=torch.float32,device=device))
    ids={}
    for arm in 'ABC':
        rows=sorted((r for r in manifest if arm in r['arms']),key=lambda r:r['index'])
        assert [r['index'] for r in rows]==list(range(100))
        ids[arm]=torch.tensor([names.index(r['uid']) for r in rows],device=device)
    assert torch.equal(ids['A'],ids['B']) and int((ids['A']!=ids['C']).sum())==40
    return b,ids

def train(args,b,ids,arm,seed,manifest_sha):
    path=args.out/f'{arm}{seed}'
    path.mkdir(exist_ok=True,parents=True)
    rng=random.Random(seed)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    device=args.device
    model=Policy().to(device)
    model.wrist.to(memory_format=torch.channels_last)
    model.tip.to(memory_format=torch.channels_last)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.99),weight_decay=1e-4,fused=device=='cuda')
    T=b[2].shape[1]
    off=torch.arange(1-HIST,1,device=device)
    fwd=torch.arange(HORIZON,device=device)
    init=torch.tensor([.19,.19,.022],device=device)
    tic=time.monotonic()
    log=(path/'loss.jsonl').open('w')
    loss_sum=torch.zeros((),device=device)
    for it in range(1,args.steps+1):
        lr=args.lr*min(it/160,1.)*(.12+.88*.5*(1+math.cos(math.pi*it/args.steps)))
        opt.param_groups[0]['lr']=lr
        B=args.batch
        epi=ids[arm][torch.randint(0,100,(B,),device=device)]
        pivot=torch.randint(0,T,(B,),device=device)
        h=(pivot[:,None]+off).clamp_min(0)
        future=(pivot[:,None]+fwd).clamp_max(T-1)
        idx=epi[:,None]
        rgb,mono,state=[x[idx,h] for x in b[:3]]
        action=b[3][idx,future]
        # Matched, causal observation perturbations. No time, force, or privileged features.
        state=state+torch.randn((B,1,3),device=device)*init
        rgb=rgb+torch.randn((B,1,1,1,1),device=device)*.024
        mono=mono*(1.+torch.randn((B,1,1,1,1),device=device)*.05)
        if arm=='A':mono.zero_()
        t=torch.randint(1,STEPS+1,(B,),device=device)
        noise=torch.randn_like(action)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',torch.bfloat16,enabled=device=='cuda'):
            loss=model(rgb,mono,state,action,t,noise).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),max(.012,2/(it+1)))
            loss_sum+=loss.detach()
        if it%100==0 or it==args.steps:
            info=dict(arm=arm,seed=seed,steps=it,mse=float(loss_sum)/((it-1)%100+1),lr=lr,
                      elapsed=time.monotonic()-tic)
            assert math.isfinite(info['mse'])
            loss_sum.zero_()
            print(json.dumps(info),file=log,flush=True)
            if it%500==0 or it==100 or it==args.steps:print(info,flush=True)
        if it==args.steps or it in args.checkpoints:
            tmp=path/f'step{it}.tmp'
            torch.save(dict(arm=arm,seed=seed,steps=it,lr=args.lr,batch=args.batch,
                       manifest_sha256=manifest_sha,weights=ema.state_dict()),tmp)
            tmp.rename(tmp.with_suffix('.pt'))
    log.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=Path('data'))
    p.add_argument('--out',type=Path,default=Path('weights'))
    p.add_argument('--seeds',type=int,nargs='+',default=[17,41,83,109,137])
    p.add_argument('--arms',nargs='+',choices=list('ABC'),default=list('ABC'))
    p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--checkpoints',nargs='*',type=int,default=[1500,3000])
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=p.parse_args()
    torch.set_float32_matmul_precision('high')
    print('training',args,'parameters',sum(p.numel() for p in Policy().parameters()),flush=True)
    b,ids=bank(args.folder,args.device)
    sha=hashlib.sha256((args.folder/'manifest.json').read_bytes()).hexdigest()
    for seed in args.seeds:
        for arm in args.arms:
            train(args,b,ids,arm,seed,sha)

if __name__=='__main__':main()
