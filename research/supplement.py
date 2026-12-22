"""Readable supplementary counts, fully derived from saved raw trajectories."""
import json
from pathlib import Path
from analysis import *

def main():
    d=table('main')
    t=d[d.pulse]
    c=t[t.arm=='C'].set_index(PAIR).sort_index()
    box=c.groupby(['preheld','tight','recovered'])[['drop','other_fail']].sum()
    box['n']=c.groupby(['preheld','tight','recovered']).size()
    box.to_csv(ROOT/'tightening.csv')
    counts(t,['arm','mu']).to_csv(ROOT/'friction.csv',index=False)
    counts(t,['arm','mass_g']).to_csv(ROOT/'mass.csv',index=False)
    x=counts(d,['arm','train_seed'])
    x.to_csv(ROOT/'overall_by_seed.csv',index=False)
    matchrows=[];cross=[]
    for alt in ('open','freeze'):
        z=table(alt).set_index(PAIR).sort_index()
        np.testing.assert_array_equal(z.index,c.index)
        matchrows.append(dict(ref='C',control=alt,**boot(c['drop'],z['drop'],(6,6))))
        for j in [True,False]:
            s=c[c.tight==j];paired=z.loc[s.index]
            cross.append(dict(control=alt,tight=j,n=len(s),both=int((s.recovered&paired.recovered).sum()),
                              only_live=int((s.recovered&~paired.recovered).sum()),
                              only_control=int((~s.recovered&paired.recovered).sum()),
                              neither=int((~s.recovered&~paired.recovered).sum())))
    pd.DataFrame(cross).to_csv(ROOT/'control_cross.csv',index=False)
    pd.DataFrame(matchrows).to_csv(ROOT/'control_drop.csv',index=False)
    oth=[]
    for name in ('main','freeze','open','early','late','mild','hard'):
        a=table(name);a=a[a.pulse]
        for arm,z in a.groupby('arm'):
            lifted=z.lifted
            pre=z.preheld
            vals=dict(variant=name,arm=arm,n=len(z),no_lift=int((~lifted).sum()),
              already_dropped=int((z.first_drop_s<=z.onset).sum()),
              not_held_other=int((~pre&lifted&~(z.first_drop_s<=z.onset)).sum()),
              held_drop=int((pre&z['drop']).sum()),
              held_fail_final_contact=int((pre&z.other_fail&(z.contact_mask_end>0)).sum()),
              held_fail_other=int((pre&z.other_fail&(z.contact_mask_end==0)).sum()),
              recovered=int(z.recovered.sum()))
            assert sum(list(vals.values())[3:])==len(z)
            oth.append(vals)
    pd.DataFrame(oth).to_csv(ROOT/'failure_types.csv',index=False)
    rows=[]
    for f in sorted(Path('weights').glob('*/loss.jsonl')):
        h=[json.loads(s) for s in f.read_text().splitlines()]
        assert len(h)==40 and all(np.isfinite(r['mse']) for r in h)
        rows.extend(h)
    train=pd.DataFrame(rows)
    train.to_csv(ROOT/'training.csv',index=False)
    fit=train[train.steps==4000]
    print('loss endpoints',fit.mse.min(),fit.mse.max(),'sum of elapsed seconds',fit.elapsed.sum())
    print(pd.DataFrame(cross).to_string(index=False))
    # Exploratory raw contrast. Compare paired pre- and post-pulse images.
    arr=np.load(ROOT/'signals.npz')['data'].astype('f8')
    dark=arr[:,:,5]+arr[:,:,6]
    q=d[(d.arm=='C')&~d.pulse].set_index(PAIR).sort_index()
    stats=c[['uid','mass_g','mu','preheld','tight','response_ms','recovered','drop','first_drop_s']].copy()
    values=dark[c.order]
    nominal=dark[q.order]
    for i in [46,47,48,49,50,51,52,53,54,55,56,57,60,65]:
        stats[f'pulse_{i:03}']=values[:,i]
        stats[f'clean_{i:03}']=nominal[:,i]
    stats.to_csv(ROOT/'contrast_C.csv')
    print('Median bilateral darkening at 0.92, 1.00, 1.04, 1.14 s, codes')
    for mask in [c.preheld&c.tight&c.recovered,c.preheld&~c.tight&c.recovered,c.preheld&c.tight&~c.recovered]:
        print(mask.sum(),np.median(values[mask][:,[46,50,52,57]],axis=0),np.median(nominal[mask][:,[46,50,52,57]],axis=0))

if __name__=='__main__':main()
