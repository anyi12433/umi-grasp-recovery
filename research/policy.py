"""Image-conditioned receding-horizon diffusion policy. No simulator imports."""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HIST=4
HORIZON=8
STEPS=64
DDIM=8
SCALE=np.array([[5.5+2.65*i,5.5+2.65*i] for i in range(HORIZON)],np.float32)

def encode_action(target, anchor, scale):
    """Relative translation at each future knot, absolute desired neutral opening."""
    offset=(target[...,:2]-anchor[:,None,:2])/scale
    g=torch.asinh((target[...,2:3]-28.1)/1.35)/1.8
    return torch.cat([offset,g],-1)

def decode_action(y, anchor, scale):
    offset=y[...,:2]*scale+anchor[:,None,:2]
    g=28.1+1.35*torch.sinh(1.8*y[...,2:3].clamp(-1.2,1.95))
    return torch.cat([offset,g],-1)

def preprocess(rgb, mono, reference):
    """uint8 RGB [n,h,w,3], grayscale [n,2,h,w] to policy image tensors."""
    rgb=F.avg_pool2d(rgb.permute(0,3,1,2).float(),2)/127.5-1.
    # Reflect right fingertip to align the two inner surfaces. Keep gray levels.
    td=reference.float()-mono.float()
    td=torch.stack((td[:,0,24:72,48:],td[:,1,24:72,:48].flip(-1)),dim=1)
    return rgb.contiguous(), (td/48.).contiguous()

class Encoder(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.layers=nn.Sequential(
            nn.Conv2d(c,24,5,2,2),nn.SiLU(),
            nn.Conv2d(24,32,3,2,1),nn.SiLU(),
            nn.Conv2d(32,48,3,2,1),nn.SiLU(),
            nn.Conv2d(48,48,3,2,1),nn.SiLU(),
            nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Linear(48*9,80),nn.LayerNorm(80))
    def forward(self,x):
        return self.layers(x.flatten(1,2).contiguous(memory_format=torch.channels_last))

class FilmBlock(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.norm=nn.LayerNorm(width,elementwise_affine=False)
        self.gate=nn.Linear(width,2*width)
        self.mlp=nn.Sequential(nn.Linear(width,2*width),nn.SiLU(),nn.Linear(2*width,width))
    def forward(self,x,ctx):
        scale,bias=self.gate(ctx).chunk(2,dim=-1)
        return x+self.mlp(self.norm(x)*(1+scale)+bias)

class Policy(nn.Module):
    """Shared network size for A/B/C. A receives an all-zero tactile residual."""
    def __init__(self, width=256):
        super().__init__()
        self.wrist=Encoder(3*HIST)
        self.tip=Encoder(2*HIST)
        self.register_buffer('center',torch.tensor([40.,20.,34.]))
        self.register_buffer('range_',torch.tensor([40.,20.,7.]))
        self.register_buffer('sc',torch.tensor(SCALE))
        self.state=nn.Sequential(nn.Linear(HIST*7,128),nn.SiLU(),nn.Linear(128,96),nn.LayerNorm(96))
        self.combine=nn.Sequential(nn.Linear(80*2+96,width),nn.SiLU(),nn.Linear(width,width))
        self.noisy=nn.Linear(3*HORIZON,width)
        self.clock=nn.Sequential(nn.Linear(48,width),nn.SiLU(),nn.Linear(width,width))
        self.blocks=nn.ModuleList([FilmBlock(width) for _ in range(3)])
        self.out=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,3*HORIZON))
        t=torch.arange(STEPS+1,dtype=torch.float32)
        ab=torch.cos(((t/STEPS+.008)/1.008)*math.pi*.5).square()
        ab=ab/ab[0].clone()
        self.register_buffer('a',ab.sqrt().view(-1,1,1))
        self.register_buffer('s',(1-ab).clamp_min(0).sqrt().view(-1,1,1))
        theta=t[:,None]*torch.exp(-math.log(1000)*torch.arange(24,dtype=torch.float32)/23)
        self.register_buffer('time_features',torch.cat([theta.sin(),theta.cos()],-1))

    def condition(self, rgb, tactile, state):
        diff=torch.diff(state,dim=1,prepend=state[:,:1])/2.
        props=torch.cat([(state-self.center)/self.range_,diff,
                         ((state[...,2:3]-29.85)/.25).clamp(-2,2)],dim=-1)
        return self.combine(torch.cat([self.wrist(rgb),self.tip(tactile),
                                       self.state(props.flatten(1))],dim=-1))

    def denoise(self,y,context,tf):
        ctx=F.silu(context+self.clock(tf))
        x=self.noisy(y.flatten(1))
        for block in self.blocks:x=block(x,ctx)
        return self.out(x).reshape(-1,HORIZON,3)

    def forward(self, rgb,tactile,state,targets,t,noise):
        cond=self.condition(rgb,tactile,state)
        x=encode_action(targets,state[:,-1],self.sc)
        noisy=self.a[t]*x+self.s[t]*noise
        x0=self.denoise(noisy,cond,self.time_features[t])
        # Direct clean-sample prediction parameterization of denoising.
        return (x0.float()-x).square().mean((1,2))

    def sample(self,rgb,tactile,state,noise,steps=DDIM):
        """Deterministic DDIM (eta=0) conditional on a supplied noise tensor."""
        ctx=self.condition(rgb,tactile,state)
        y=noise
        times=[round(k*STEPS/steps) for k in range(steps,-1,-1)]
        for current,nxt in zip(times,times[1:]):
            x0=self.denoise(y,ctx,self.time_features[current:current+1])
            eps=(y-self.a[current]*x0)/self.s[current]
            y=self.a[nxt]*x0+self.s[nxt]*eps
        return decode_action(y,state[:,-1],self.sc)

def load(path,device):
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    net=Policy()
    net.load_state_dict(ckpt['weights'])
    net.to(device).eval()
    return net,ckpt['arm'],ckpt['seed']
