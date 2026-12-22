"""Post-hoc window substitutions and paired checks on the C policies."""
import numpy as np,pandas as pd
from analysis import ROOT,PAIR,boot,table,counts

def main():
    z=pd.read_csv(ROOT/'window.csv')
    z['pulse']=z.pulse_N>0
    z['no_lift']=~z.lifted
    z['other_fail']=~(z.no_lift|z['drop']|z.success)
    z['tight']=z.peak_tighten>.6
    base=table('main')
    c=base[(base.arm=='C')&base.pulse].set_index(PAIR).sort_index()
    live=z[z.diagnostic=='live'].set_index(PAIR).sort_index()
    rows=[]
    for tag in ('live','hold','R','T','P','RT','RP','TP','RTP'):
        p=z[z.diagnostic==tag].set_index(PAIR).sort_index()
        assert p.index.equals(live.index) and p.index.equals(c.index)
        for key in ('seed','onset','pulse_N','dx','dy','start','mass_g','mu'):
            np.testing.assert_array_equal(p[key],c[key])
        q=boot(p.recovered,live.recovered,(6,6))
        d=boot(p['drop'],live['drop'],(6,6))
        rows.append(dict(mode=tag,**q,drop_n=d['x_n'],drop_pct=d['x_pct'],drop_diff=d['diff_pp'],
                         drop_lo=d['lo'],drop_hi=d['hi'],no_lift=int(p.no_lift.sum()),
                         end_hold_n=int(p.end_hold.sum()),tight_n=int(p.tight.sum()),
                         tight_median_ms=p.response_ms.dropna().median() if p.tight.any() else np.nan,
                         same_as_main=int(p.same_main_outcome.sum()),pre_max_mm=p.pre_max_mm.max(),
                         max_action_diff_mm=p.max_action_diff_mm.max(),window_clean_diff_mm=p.window_clean_diff_mm.max()))
    t=pd.DataFrame(rows)
    t.to_csv(ROOT/'window_summary.csv',index=False)
    print(t[['mode','n','x_n','drop_n','end_hold_n','tight_n','diff_pp','lo','hi']].round(2).to_string(index=False))
    a=counts(z,['diagnostic','train_seed'])
    a.to_csv(ROOT/'window_by_seed.csv',index=False)
    print('live vs main',t.iloc[0][['same_as_main','max_action_diff_mm']].to_dict())
    print('max pre-onset target and state differences',float(z.pre_max_mm.max()),float(z.pre_max_state_mm.max()))
    print('all-substituted vs clean max through 1.22 s',float(t.iloc[-1].window_clean_diff_mm))

if __name__=='__main__':main()
