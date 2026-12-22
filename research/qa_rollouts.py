"""Independent recomputation from 250 Hz traces. No policy code is used."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from design import SEEDS,ARMS,eval_cases,GRID
from world import DT,N

def check(cond,msg):
    if not cond:raise RuntimeError(msg)

def score(truth,info):
    x,z,g,bx,by,h,mask,f=truth.T
    check(truth.shape==(650,8) and np.isfinite(truth).all(),'trace length/finite')
    check(np.isin(mask,[0,1,2,3]).all(),'pad indicators')
    # Evaluate drop again with a sequential state machine, not the simulator's code.
    elevated=False
    fail=False
    count=0
    onset_idx=round(info['onset']/.004)-1
    for j,(a,b,height,contact) in enumerate(zip(bx,by,h,mask)):
        if height>=10:elevated=True
        if elevated:
            count=count+1 if height>5 and not contact else 0
            if count>=4 or (height<1 and np.hypot(80-a,b)>4):fail=True
        if j==onset_idx:
            valid=height>25 and contact==3 and not fail
    dist=np.hypot(80-bx[-1],by[-1])
    place=max(h)>30 and dist<3 and -1<h[-1]<1 and not mask[-1] and not info['unexpected']
    success=place and not fail
    pulse=info['pulse_N']
    actual=bool(pulse and valid and success)
    for k,v in dict(lifted=elevated,drop=fail,preheld=valid,placed=place,success=success,recovered=actual).items():
        check(info[k]==v,k)
    check(abs(info['xy_error']-dist)<1e-6,'xy error')
    check(np.isclose(f.sum()*-.004,pulse*.1,rtol=0,atol=1e-9),'pulse impulse')
    check(np.isclose(info['mass_g'],info['mass_kg']*1000),'mass')
    if info['effective_mu'] is not None:
        check(np.isclose(info['effective_mu'],info['mu']),'mu')
    if pulse:
        check(np.where(f<0)[0][0]==onset_idx+1 and (f<0).sum()==50,'onset')
    # Strict free-air loss, excluding premature off-target setdown.
    lifted=np.maximum.accumulate(h)>=10
    length=np.convolve(((h>5)&(mask==0)&lifted).astype(int),np.ones(4),'valid')
    return {'air_drop':bool(np.any(length==4)),'extra_early_landing':bool(fail and not np.any(length==4)),
            'final_z':float(h[-1]),'contact_mask_end':int(mask[-1]),
            'late_separation':bool(np.any((h>5)&(mask==0)&lifted))}

def validate(path,require_images=False):
    with np.load(path,allow_pickle=False) as f:
        row=json.loads(str(f['meta']))
        truth=f['truth']
        if 'state' in f:
            state=f['state']
            check(np.allclose(state[1:],truth[4:-1:5,:3],rtol=0,atol=1e-8),'alignment')
            check(f['plan'].shape==(130,8,3),'plan')
        action=f['action']
        check(action.shape==(130,3) and np.isfinite(action).all(),'action')
        check(row['uid']==path.stem and path.parent.name==row['arm']+str(row['train_seed']),'ID')
        check(np.all(action>=[-10.,0.,24.]) and np.all(action<=[90.,50.,48.]),'travel limits')
        row.update(score(truth,row))
    if require_images:
        import h5py
        with h5py.File(path.with_suffix('.h5')) as f:
            check(f['rgb'].shape==(N,96,128,3) and f['mono'].shape==(N,2,96,96),'images')
    row['replicate']=int(row['uid'].split('_')[2])
    row['identity']=int(row['uid'].split('_')[1])
    return row

def summarize(folder,split='test',arms=ARMS,seeds=SEEDS,variant='main',images=False):
    import csv
    count=0
    cases=eval_cases(split,1 if variant in ['early','late','mild','hard'] else None)
    if variant!='main':cases=[v for v in cases if v.pulse_N]
    rows=[]
    for arm in arms:
        for s in seeds:
            for case in cases:
                f=folder/f'{arm}{s}'/(case.uid+'.npz')
                row=validate(f,images)
                for k in ('mass_g','mu','seed','dx','dy','start'):
                    check(abs(row[k]-getattr(case,k))<=1e-12,f'{f} {k}')
                peak={'mild':.75,'hard':1.35}.get(variant,case.pulse_N)
                onset={'early':.78,'late':1.18}.get(variant,case.onset)
                check(row['onset']==onset and row['pulse_N']==peak,'dose')
                rows.append(row)
                count+=1
    check(len(list(folder.glob('*/*.npz')))==count,'unexpected extra trials')
    if split=='test' and variant=='main':
        plan=json.loads(Path('plan/protocol.json').read_text())['order']
        check(len(plan)==len(rows),'wrong number of planned trials')
        for row in rows:
            check(plan[row['order']]==[row['train_seed'],row['arm'],row['uid']],'test schedule order')
    return rows

def export(rows,out):
    import csv
    out.parent.mkdir(exist_ok=True,parents=True)
    keys=sorted(set().union(*(r.keys() for r in rows)))
    with out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(out,len(rows),'verified',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kinds',nargs='*',default=['val','main','freeze','open','early','late','mild','hard'])
    p.add_argument('--images',action='store_true')
    p.add_argument('--out',default=Path('results'),type=Path)
    args=p.parse_args()
    for name in args.kinds:
        val=name=='val'
        rows=summarize(Path('val/main' if val else 'trials/'+name),split='val' if val else 'test',
                arms=('C',) if name in ('freeze','open') else ARMS,variant='main' if val else name,
                images=args.images and name in ('val','main'))
        export(rows,args.out/(name+'.csv'))
