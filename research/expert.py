"""State-based teacher, used only for simulation demonstrations and diagnostics."""
from dataclasses import asdict
from world import *

def teach(w,spec,speed=1.,gap=BASE_GAP,feedback=False,obs=None,save=False):
    w.reset(spec)
    first=None
    frames=[]; cmds=[]; signals=[]
    for i in range(N):
        t=i*DT
        q=w.d.qpos
        slip=(q[2]+.012-q[10])*1000
        if feedback and first is None and q[2]>.005 and slip>.36 and .30<t*speed<1.48:
            first=t
        desired=gap if first is None else gap-(gap-25.)*min(1,(t+DT-first)/.04)
        a=motion((t+DT)*speed,spec.start,desired)
        if save:
            frames.append(w.images())
            cmds.append(a.copy())
            signals.append(w.proprio())
        w.advance(a)
    row=dict(**asdict(spec),speed=speed,base_gap=gap,feedback=feedback,act_time=first,**w.metrics())
    row['reacted_after']=bool(first is not None and first>spec.onset and first-spec.onset<.24)
    if not save:
        return row
    rgb,mono=zip(*frames)
    return row, dict(rgb=np.stack(rgb), mono=np.stack(mono), state=np.array(signals),
                     action=np.array(cmds), truth=np.array(w.mark))

def init():
    global w
    w=World()

def calibrate(entry):
    spec,speed,gap,replace_episode=entry
    for h in (gap,gap-.15,gap-.32,gap-.5):
        nom=teach(w,spec,speed,h)
        if nom['success']:break
    if not nom['success']:raise ValueError(spec)
    if not replace_episode:return nom,None,[]
    from design import recovery_candidates
    log=[]
    for i,candidate in enumerate(recovery_candidates(spec,speed)):
        rec=teach(w,candidate,speed,h,True)
        log.append(rec)
        if rec['recovered'] and rec['reacted_after']:
            return nom,rec,log
    return nom,None,log

def pilot_job(params):
    return teach(w,*params)

def run_pilot():
    from multiprocessing import get_context
    from itertools import product
    from design import identities, training_pairs
    from pathlib import Path
    import json
    jobs=[(Trial(f'pilot_{i}_{p}_{int(feedback)}',m,mu,999,p,T0,.25,.5,42.),1.,BASE_GAP,feedback)
          for i,(m,mu) in enumerate(identities('train')) for p,feedback in product([0.,.75,1.05,1.35],[False,True])]
    out=Path('data')
    out.mkdir(exist_ok=True)
    with get_context('spawn').Pool(6,initializer=init) as pool:
        pilot=pool.map(pilot_job,jobs)
        cases=pool.map(calibrate,list(training_pairs()))
    (out/'pilot.json').write_text(json.dumps(pilot,indent=1))
    (out/'teacher_selection.json').write_text(json.dumps(cases,indent=1))
    for p,feedback in product([0.,.75,1.05,1.35],[False,True]):
        sub=[r for r in pilot if r['pulse_N']==p and r['feedback']==feedback]
        print(p,feedback, {k:sum(r[k] for r in sub) for k in ['preheld','success','drop','recovered','reacted_after']})
    print('nominal',len(cases),'recovery',sum(bool(b) for _,b,_ in cases))
    print('fallback',[(a['uid'],a['base_gap']) for a,b,log in cases if a['base_gap']!=BASE_GAP])
    print('missed',[(a['uid'],a['mu'],a['mass_g'],[r['act_time'] for r in log]) for a,b,log in cases if log and b is None])

if __name__=='__main__':
    run_pilot()
