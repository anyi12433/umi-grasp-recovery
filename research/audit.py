"""Check matched treatments, no train/test overlap, and loadable trained policies."""
from pathlib import Path
import itertools,hashlib,json,argparse
import h5py,numpy as np
from design import GRID,SEEDS,ARMS,eval_cases
from world import N,DT

def require(test,reason):
    if not test:raise ValueError(reason)

def audit_data():
    rows=json.loads(Path('data/manifest.json').read_text())
    assert len(rows)==140
    for a,b in itertools.combinations(GRID,2):
        for p,q in zip(GRID[a],GRID[b]): require(set(p).isdisjoint(q),'factor overlap')
    parts={s:sorted([r for r in rows if s in r['arms']],key=lambda r:r['index']) for s in ARMS}
    require(parts['A']==parts['B'],'unequal A/B')
    pairs=0
    rgb_delta=0
    rgb_total=0
    with h5py.File('data/demos.h5') as f:
        for i,(a,c) in enumerate(zip(parts['A'],parts['C'],strict=True)):
            require(a['index']==i and c['index']==i,'ordering')
            for k in ['seed','mass_g','mu','dx','dy','start','base_gap','speed']:
                require(a[k]==c[k],f'nonpaired {k}')
            if a['uid']!=c['uid']:
                pairs+=1
                require(c['reacted_after'] and c['recovered'] and c['feedback'],'not a recovery')
                prefix=round(c['onset']/DT)
                delta=np.abs(f[a['uid']]['rgb'][:prefix].astype('i2')-f[c['uid']]['rgb'][:prefix])
                rgb_delta+=int(np.count_nonzero(delta))
                rgb_total+=delta.size
                require(delta.max()<=1, 'pre-onset RGB code discrepancy exceeds 1/255')
                for k in ('mono','state','action'):
                    np.testing.assert_array_equal(f[a['uid']][k][:prefix],f[c['uid']][k][:prefix])
        require(pairs==40,'wrong recovery count')
        for r in rows:
            group=f[r['uid']]
            require(group['rgb'].shape==(N,96,128,3) and group['mono'].shape==(N,2,96,96),'image shape')
            require(r['mu']==r['effective_mu'] and r['success'] and not r['drop'],'physics')
            digest=hashlib.sha256(b''.join(group[k][:].tobytes() for k in ('rgb','mono','state','action','truth'))).hexdigest()
            require(r['sha256']==digest,'demonstration checksum')
            np.testing.assert_allclose(group['state'][1:],group['truth'][4:-1:5,:3],atol=1e-8)
    print('Verified 140 episodes, 40 matched replacements with identical pre-onset tactile, state and command data.')

    print('Pre-onset RGB differences <= 1 LSB:',rgb_delta,'/',rgb_total)

def audit_models(seeds):
    import torch
    from policy import load,preprocess,HIST,HORIZON
    from rollout import Agent
    torch.set_num_threads(1)
    sha=hashlib.sha256(Path('data/manifest.json').read_bytes()).hexdigest()
    with h5py.File('data/demos.h5') as f:
        gray=f['gray_reference'][:]
        key='train_05_02_recovery'
        obs=(f[key]['rgb'][55],f[key]['mono'][55],f[key]['state'][55])
        clean=(obs[0],np.stack([gray,gray]),obs[2])
    for seed in seeds:
        checks=[]
        for arm in ARMS:
            pt=f'weights/{arm}{seed}/step4000.pt'
            c=torch.load(pt,map_location='cpu',weights_only=True)
            require(c['manifest_sha256']==sha,'wrong data hash')
            require(c['seed']==seed and c['arm']==arm and c['steps']==4000 and c['batch']==128,'training setup')
            agent=Agent(pt,gray,device='cpu',use_graph=False)
            n=sum(v.numel() for v in agent.model.parameters())
            require(n==1587624,'model size')
            agent.reset(123)
            y=agent.propose(obs)
            agent.reset(123)
            yref=agent.propose(clean)
            require(np.isfinite(y).all() and np.isfinite(yref).all(),'invalid predictions')
            if arm=='A':np.testing.assert_array_equal(y,yref)
            checks.append(round(float(np.max(abs(y-yref))),6))
        print('CPU load, arm, step, data-hash checks',seed,'single-input intervention max |delta|',checks)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='*',type=int,default=list(SEEDS))
    a=p.parse_args()
    audit_data()
    if a.seeds:audit_models(a.seeds)
