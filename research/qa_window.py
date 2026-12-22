"""Recalculate and match every exploratory intervention against the assigned start."""
import argparse,json
from pathlib import Path
import numpy as np
from qa_rollouts import validate,check,export
from window import jobs,VARIANTS,BEGIN,END

def run(out):
    full=[]
    for j,(seed,trial) in enumerate(jobs()):
        sub=Path('C'+str(seed))/(trial.uid+'.npz')
        base=Path('trials/main')/sub
        with np.load(base) as source:
            meta=json.loads(str(source['meta']))
            ref=source['action']
            truth=source['truth']
        with np.load(base.with_name(trial.uid[:-1]+'0.npz')) as source:clean=source['action']
        for mode in VARIANTS:
            path=Path('trials/window')/mode/sub
            r=validate(path)
            check(r['order']==j and r['diagnostic']==mode and r['variant']=='window','window order')
            for k in ('seed','start','dx','dy','pulse_N','onset','mass_g','mu','train_seed','arm','uid'):
                check(r[k]==meta[k],k)
            with np.load(path) as z:
                ctrl=z['action']
                r['pre_max_mm']=float(abs(ctrl[:BEGIN]-ref[:BEGIN]).max())
                r['max_action_diff_mm']=float(abs(ctrl-ref).max())
                r['window_clean_diff_mm']=float(abs(ctrl[:END]-clean[:END]).max())
                r['same_main_outcome']=all(r[k]==meta[k] for k in ('drop','lifted','recovered','success','preheld'))
                r['pre_max_state_mm']=float(abs(z['truth'][:BEGIN*5,:6]-truth[:BEGIN*5,:6]).max())
                r['end_hold']=bool(r['lifted'] and not r['drop'] and r['contact_mask_end']!=0)
                check(np.isclose(ctrl[BEGIN-5:BEGIN,2].mean()-ctrl[BEGIN:END,2].min(),r['peak_tighten']),'closure')
            full.append(r)
        if j%100==99:print(j+1,'/ 900 sets verified',flush=True)
    check(len(list(Path('trials/window').glob('*/*/*.npz')))==len(full),'extra files')
    export(full,out/'window.csv')
    live=[r for r in full if r['diagnostic']=='live']
    print('Live repeat same outcomes',sum(r['same_main_outcome'] for r in live),'of',len(live),
          'max action discrepancy (mm)',max(r['max_action_diff_mm'] for r in live))
    print('Max pre-onset control/state delta (mm)',max(r['pre_max_mm'] for r in full),max(r['pre_max_state_mm'] for r in full))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('results'))
    run(p.parse_args().out)
