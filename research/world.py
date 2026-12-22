"""L10 pick, carry and place in MuJoCo. All public distances in mm, time in s."""
import math
from dataclasses import dataclass, asdict
import numpy as np
import mujoco as mj
import demo
from tactile_rgb import Optics, TactileCamera

DT=.02
SUB=4  # 4 x 1 ms between servo setpoint updates
SECONDS=2.60
N=int(round(SECONDS/DT))
BASE_GAP=28.1
T0=0.94
DURATION=.20
PEAK_N=1.05
W,H,S=128,96,96

@dataclass(frozen=True)
class Trial:
    uid: str
    mass_g: float
    mu: float
    seed: int
    pulse_N: float=0.
    onset: float=T0
    dx: float=0.
    dy: float=0.
    start: float=42.

def ramp(t,a,b):
    p=min(1.,max(0.,(t-a)/(b-a)))
    return p*p*(3.-2.*p)

def motion(t, start=42., gap=BASE_GAP):
    """Expert target coordinates only. No reference path is used at inference."""
    x=80*ramp(t,.60,1.44)
    z=40*(ramp(t,.238,.68)-ramp(t,1.36,1.82))
    g=start+(gap-start)*ramp(t,-.025,.235)
    g+=(44-g)*ramp(t,1.85,2.08)
    return np.array([x,z,g],dtype=np.float64)

def force_at(t,trial):
    u=(t-trial.onset)/DURATION
    return -trial.pulse_N*math.sin(math.pi*u)**2 if 0.<u<1. else 0.

def command(a):
    return (.083444-.001*a[2])*.5,.001*a[0],0.,.001*a[1]

class World:
    def __init__(self, cameras=False, high=False):
        self.m,self.d=demo.load('L10')
        m,d=self.m,self.d
        assert [m.actuator(i).name for i in range(4)] == [
            'fingers_actuator','gripper_joint_x_act','gripper_joint_y_act','gripper_joint_z_act']
        self.block=m.body('block').id
        self.object=m.geom('object').id
        self.pad_ids=[m.geom('pad_'+s).id for s in 'LR']
        self.allowed={*self.pad_ids,m.geom('table').id,self.object}
        self.inertia=m.body_inertia[self.block].copy()
        self.renderer=None
        if cameras:
            a=math.radians(-30)/2
            m.cam_quat[0]=[-math.sin(a),math.cos(a),0,0]
            m.cam_fovy[0]=54.
            if not high:
                m.vis.quality.shadowsize=768
            self.renderer=mj.Renderer(m,height=360 if high else H,width=480 if high else W)
            self.cam=TactileCamera(demo.taxel_xyz(m,d,'L'),Optics(size=224 if high else S))
        self.high=high

    def reset(self,spec):
        self.trial=spec
        m,d=self.m,self.d
        m.body_mass[self.block]=spec.mass_g*.001
        m.body_inertia[self.block]=self.inertia*(spec.mass_g/40.)
        # Pads have priority=2, box priority=0. Set the effective material pair
        # on BOTH pads. Keep the table's effective friction constant (mu<=1).
        m.geom_friction[[*self.pad_ids,self.object],0]=spec.mu
        mj.mj_setConst(m,d)
        mj.mj_resetData(m,d)
        d.qpos[6:8]=(.083444-spec.start*.001)/2
        d.qpos[8:10]+=np.array([spec.dx,spec.dy])*.001
        self.prev=np.array([0.,0.,spec.start],dtype=np.float64)
        d.ctrl[:4]=command(self.prev)
        mj.mj_forward(m,d)
        self.i=0
        self.wrong=False
        self.effective=None
        self.mark=[]

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer=None

    def proprio(self):
        q=self.d.qpos
        # Reference translation of the mount with its fixed orientation.
        return np.array([1000*q[0],1000*q[2],83.444-1000*(q[6]+q[7])])

    def images(self):
        """The only time-varying inputs to the mono optical model are depth taxels."""
        self.renderer.update_scene(self.d,camera=0)
        rgb=self.renderer.render()
        cam=self.cam
        mono=[]
        for s in 'LR':
            d=demo.depth(self.d,s).astype('f')
            a=cam.gray_background.copy()
            if d.any():
                h=cam.weights@(1000*d)
                spread=cam.weights@(cam.spread@(1000*d))
                delta=h+cam.cfg.bulge_fraction*(h-spread)
                amp=np.exp(-cam.cfg.attenuation_per_mm*delta)
                a[cam.mask]=np.rint(a[cam.mask]*amp).clip(0,255).astype('uint8')
            mono.append(a)
        return rgb,np.stack(mono)

    def advance(self, a, audit=True):
        """5 linear interpolation subtargets at 250 Hz, MuJoCo integrates at 1 kHz."""
        m,d=self.m,self.d
        if not np.isfinite(a).all():
            raise ValueError('Nonfinite action')
        init=self.prev
        for k in range(5):
            t=self.i*DT+k*.004
            d.ctrl[:4]=command(init+(a-init)*((k+1)*.2))
            d.xfrc_applied[self.block,2]=force_at(t+.002,self.trial)
            mj.mj_step(m,d,nstep=SUB)
            if audit:
                q=d.qpos
                flag=0
                for c in d.contact:
                    a1,a2=c.geom
                    if a1!=self.object and a2!=self.object: continue
                    other=a2 if a1==self.object else a1
                    if other in self.pad_ids:
                        flag|=1 if other==self.pad_ids[0] else 2
                        if self.effective is None:
                            self.effective=float(c.friction[0])
                            if abs(self.effective-self.trial.mu)>1e-7:
                                raise ValueError('Contact mu mismatch')
                    elif other not in self.allowed:
                        self.wrong=True
                self.mark.append((q[0]*1e3,q[2]*1e3,83.444-1e3*(q[6]+q[7]),
                    q[8]*1e3,q[9]*1e3+3,q[10]*1e3-12,flag,d.xfrc_applied[self.block,2]))
        self.prev=a.copy()
        self.i+=1
        mj.mj_forward(m,d)

    def metrics(self):
        # Physical outcome labels, never returned by proprio or images.
        x,z,g,bx,by,bz,contact,f=np.asarray(self.mark).T
        if any(w.number for w in self.d.warning) or not np.isfinite(bz).all():
            raise ValueError('Physics warning')
        ever=np.maximum.accumulate(bz)>=10.
        dist=np.hypot(bx-80,by)
        # A drop requires prior lift, then sustained separation in free air
        # or premature landing away from goal. A non-lift is a separate failure.
        supports=(contact>0)
        airborne=(bz>5.) & (~supports)
        lost=ever & airborne
        premature=ever & (bz<1.) & (dist>4.)
        free_end=np.convolve(lost.astype(int),np.ones(4,dtype=int),'full')[:len(bz)]>=4
        failed=free_end | premature
        drop=bool(failed.any())
        placed=bool(bz.max()>30 and dist[-1]<3 and abs(bz[-1])<1 and
                    contact[-1]==0 and not self.wrong)
        i=int(round(self.trial.onset/.004))-1
        valid=bool(bz[i]>25 and contact[i]==3 and not failed[:i+1].any())
        success=bool(placed and not drop)
        pre=(np.arange(len(z))+1)*.004 < self.trial.onset
        channel=pre & (z>30.)
        response=(~pre) & ((np.arange(len(z))+1)*.004 < self.trial.onset+.32)
        return dict(drop=drop,lifted=bool(ever[-1]),placed=placed,success=success,
                preheld=valid,recovered=bool(success and valid and self.trial.pulse_N>0),
                max_lift=float(bz.max()),xy_error=float(dist[-1]),unexpected=self.wrong,
                mass_kg=float(self.m.body_mass[self.block]),effective_mu=self.effective,
                peak_slip_mm=float((z-bz)[i:i+85].max()),pulse_impulse_Ns=float(-f.sum()*.004),
                pre_gap=float(np.mean(g[channel])) if channel.any() else None,
                pulse_min_gap=float(np.min(g[response])),
                min_gap=float(g.min()),pre_z=float(bz[i]),first_drop_s=float((failed.argmax()+1)*.004) if drop else None)
