"""Object identities, paired starts and locked data assignments."""
from itertools import product
from dataclasses import asdict,replace
import numpy as np
from world import Trial, PEAK_N, T0

GRID={
'train': ([40,55,70,85,100],[.34,.42,.50,.58,.66]),
'val': ([47,74,94],[.36,.49,.61]),
'test': ([43,51,63,79,90,104],[.32,.38,.46,.54,.62,.70])}
ARMS=('A','B','C')
SEEDS=(17,41,83,109,137)
REPS=5

def identities(split):
    return list(product(*GRID[split]))

def eval_cases(split, reps=None):
    trials=[]
    for obj,(m,mu) in enumerate(identities(split)):
        for r in range(reps or (REPS if split=='test' else 2)):
            seed=(300000 if split=='test' else 200000)+100*obj+r
            rng=np.random.default_rng(seed)
            dx,dy,start=rng.uniform([-.7,-1.,40.],[.7,1.,44.])
            for pulse in (0.,PEAK_N):
                code=f'{split}_{obj:02}_{r:02}_{int(pulse>0)}'
                trials.append(Trial(code,m,mu,seed,pulse,T0,dx,dy,start))
    return trials

def training_pairs():
    """One hundred matched base scenarios. C replaces 40 of the 100 episodes."""
    for obj,(m,mu) in enumerate(identities('train')):
        for r in range(4):
            seed=100000+obj*100+r
            rng=np.random.default_rng(seed)
            dx,dy,start=rng.uniform([-.9,-1.2,39.5],[.9,1.2,44.5])
            speed=float(rng.uniform(.957,1.045))
            # One hard training corner needs a modestly firmer nominal grip.
            gap=28.1 if not (m==100 and mu==.34) else 27.72
            yield Trial(f'train_{obj:02}_{r:02}',m,mu,seed,0.,T0,dx,dy,start),speed,gap,(r==0 or (r==2 and (obj%5 in (0,2,4))))

def recovery_candidates(spec,speed):
    rng=np.random.default_rng(spec.seed+39000)
    # Vary onset and severity across training. Test perturbation is fixed.
    base=1.35*2*spec.mu-.00981*spec.mass_g
    for j in range(18):
        onset=round(float(rng.uniform(.765,1.205)/speed)/.02)*.02
        peak=float(np.clip(base+rng.uniform(.14,.57),.20,1.85))
        yield replace(spec,uid=spec.uid+'_recovery',pulse_N=peak,onset=onset)
