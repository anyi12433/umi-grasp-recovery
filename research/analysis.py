"""Pre-specified paired object analyses, plus descriptive counterfactual checks."""
from pathlib import Path
import json, argparse
import pandas as pd
import numpy as np

ROOT=Path('results')
NBOOT=20000
PAIR=['identity','replicate','train_seed']
ARM=['A','B','C']

def table(name):
    d=pd.read_csv(ROOT/f'{name}.csv')
    d['pulse']=d.pulse_N>0
    d['tight']=(d.peak_tighten>.6) if 'peak_tighten' in d else False
    d['no_lift']=~d.lifted
    d['other_fail']=~(d.no_lift|d['drop']|d.success)
    d['fail_before']=~d.preheld
    d['condition']=np.where(d.pulse,'pulse','clean')
    assert not d.duplicated(PAIR+['arm','pulse']).any()
    assert not ((d['drop'] & d.success) | (d.no_lift & d['drop'])).any()
    return d

def boot(x,y,grid):
    """Whole-identity and crossed sensitivity intervals on paired differences.
    Input vectors have the same MultiIndex (identity, replicate, train_seed).
    """
    assert x.index.equals(y.index)
    delta=x.astype(float)-y.astype(float)
    mass,mu=grid
    mat=delta.groupby(level=['identity','train_seed']).mean().unstack().to_numpy()
    assert np.isfinite(mat).all() and len(mat)==mass*mu
    no,ns=mat.shape
    rng=np.random.default_rng(784812)
    def sample(n):return rng.multinomial(n,np.ones(n)/n,size=NBOOT)/float(n)
    objects=sample(no)
    seeds=sample(ns)
    factors=(sample(mass)[:,:,None]*sample(mu)[:,None,:]).reshape(NBOOT,no)
    def pct(z):
        return np.percentile(z*100,[2.5,97.5]).tolist()
    lo,hi=pct(objects@mat.mean(axis=1))
    l2,h2=pct(((objects@mat)*seeds).sum(axis=1))
    l3,h3=pct(((factors@mat)*seeds).sum(axis=1))
    dx=(x.astype(int)-y.astype(int))
    return dict(n=len(delta),x_n=int(x.sum()),y_n=int(y.sum()),x_pct=100*x.mean(),y_pct=100*y.mean(),
                diff_pp=delta.mean()*100,lo=lo,hi=hi,lo_seed=l2,hi_seed=h2,lo_grid=l3,hi_grid=h3,
                only_x=int((dx>0).sum()),only_y=int((dx<0).sum()),both=int((x&y).sum()),
                neither=int((~x&~y).sum()))

def match(data,arm,k,agg):
    """With agg=True keep the pulse status as a fourth paired index."""
    return data[data.arm==arm].set_index(PAIR+(['pulse'] if agg else []))[k].sort_index()

def compare(d,grid):
    rows=[]
    for tag,x,y,k,sl in [('RQ1','B','A','drop',d),('RQ2','C','B','recovered',d[d.pulse]),
            ('drop_clean','B','A','drop',d[~d.pulse]),('drop_pulse','B','A','drop',d[d.pulse]),
            ('C_B_drop_pulse','C','B','drop',d[d.pulse]),
            ('C_B_clean_completion','C','B','success',d[~d.pulse]),
            ('B_A_pulse_completion','B','A','success',d[d.pulse]),
            ('C_A_recovery','C','A','recovered',d[d.pulse]),
            ('C_B_airborne_pulse','C','B','air_drop',d[d.pulse])]:
        v=boot(match(sl,x,k,sl is d),match(sl,y,k,sl is d),grid)
        rows.append(dict(contrast=tag,x=x,y=y,metric=k,**v))
    return pd.DataFrame(rows)

def counts(d,groups):
    keys=['no_lift','lifted','drop','air_drop','extra_early_landing','placed','success','preheld',
          'recovered','other_fail','tight','unexpected']
    result=d.groupby(groups)[keys].sum()
    result['n']=d.groupby(groups).size()
    result['drop_pct']=100*result['drop']/result.n
    result['drop_lifted_pct']=100*result['drop']/result.lifted.replace(0,np.nan)
    result['completion_pct']=100*result.success/result.n
    result['disturbed_n']=d.groupby(groups).pulse.sum()
    result['recovery_pct']=100*result.recovered/result.disturbed_n.replace(0,np.nan)
    if 'condition' in groups:
        result.loc[result.index.get_level_values('condition')=='clean','recovery_pct']=np.nan
    if 'peak_tighten' in d:
        result['pre_cmd']=d.groupby(groups).pre_cmd.mean()
        result['mean_tighten']=d.groupby(groups).peak_tighten.mean()
        result['response_median_ms']=d.groupby(groups).response_ms.median()
    return result.reset_index()

def summarize_primary(d,tag=''):
    grid=(3,3) if tag else (6,6)
    test=d[d.pulse]
    clean=d[~d.pulse]
    for field in ['dx','dy','mass_g','mu','start','seed']:
        assert d.groupby(PAIR)[field].nunique().max()==1,field
    tabs={'rates':counts(d,['arm','condition']),'overall':counts(d,['arm']),
          'by_object':counts(d,['mass_g','mu','arm','condition']),
          'by_seed':counts(d,['train_seed','arm','condition']),
          'differences':compare(d,grid)}
    for key,tab in tabs.items():tab.to_csv(ROOT/f'{tag}{key}.csv',index=False)
    print(tabs['rates'][['arm','condition','n','lifted','drop','success','recovered','tight']].to_string(index=False))
    print(tabs['differences'].iloc[:2][['contrast','diff_pp','lo','hi','lo_grid','hi_grid']].to_string(index=False))
    # Conditional rates only. Avoid pooling across unmatched failures to lift.
    pref=test.pivot(index=PAIR,columns='arm',values='preheld').all(axis=1)
    lifted=test.pivot(index=PAIR,columns='arm',values='lifted').all(axis=1)
    paired=clean.pivot(index=PAIR,columns='arm',values='success').all(axis=1)
    conditional=[]
    for subset,mask in [('all_preheld',pref),('all_lifted',lifted),('all_clean_success',paired)]:
        for a in ARM:
            t=test[test.arm==a].set_index(PAIR).sort_index().loc[mask]
            conditional.append(dict(subset=subset,arm=a,n=len(t),recovered=int(t.recovered.sum()),
                 drop=int(t['drop'].sum()),recovery_pct=t.recovered.mean()*100,drop_pct=t['drop'].mean()*100))
    pd.DataFrame(conditional).to_csv(ROOT/f'{tag}conditional.csv',index=False)
    # Difference in post-onset closure using a matched clean counterpart.
    response=[]
    for a in ARM:
        norm=clean[clean.arm==a].set_index(PAIR).sort_index()
        pulse=test[test.arm==a].set_index(PAIR).sort_index()
        for name,sub in [('all',pulse),('clean_success',pulse[norm.success]),('preheld',pulse[pulse.preheld])]:
            base=norm.loc[sub.index]
            response.append(dict(arm=a,subset=name,n=len(sub),pre_gap=sub.pre_gap.mean(),
                mean_cmd_before=sub.pre_cmd.mean(),mean_cmd_before_clean=base.pre_cmd.mean(),
                mean_reduction=sub.peak_tighten.mean(),mean_reduction_clean=base.peak_tighten.mean(),
                tight_n=int(sub.tight.sum()),tight_and_recovered=int((sub.tight&sub.recovered).sum()),
                no_tight_and_recovered=int((~sub.tight&sub.recovered).sum()),
                paired_cmd_reduction=(sub.peak_tighten-base.peak_tighten).mean(),
                median_tight_latency_ms=sub.response_ms.median() if sub.response_ms.notna().any() else np.nan))
    pd.DataFrame(response).to_csv(ROOT/f'{tag}response.csv',index=False)

def diagnostics(d):
    test=d[d.pulse]
    c=test[test.arm=='C'].set_index(PAIR).sort_index()
    diagnostics=[]
    for e in ('freeze','open'):
        z=table(e).set_index(PAIR).sort_index()
        assert z.index.equals(c.index)
        for col in ('mass_g','mu','seed','onset','pulse_N'):
            np.testing.assert_array_equal(c[col],z[col])
        diagnostics.append(dict(contrast='C_minus_'+e,**boot(c.recovered,z.recovered,(6,6))))
    stress=[]
    for variant in ('mild','main','hard','early','late'):
        z=test[test.replicate.eq(0)] if variant=='main' else table(variant)
        tab=counts(z,['arm'])
        tab['variant']=variant
        tab['onset_s']=z.onset.iloc[0]
        tab['peak_N']=z.pulse_N.iloc[0]
        stress.append(tab)
        diagnostics.append(dict(contrast='C_minus_B_'+variant,**boot(
            match(z,'C','recovered',False),match(z,'B','recovered',False),(6,6))))
    pd.concat(stress,ignore_index=True).to_csv(ROOT/'stress.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(ROOT/'diagnostics.csv',index=False)
    print(pd.DataFrame(diagnostics)[['contrast','x_n','y_n','diff_pp','lo','hi']].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--kind',choices=['val','main','all'],default='all')
    args=p.parse_args()
    if args.kind in ('val','all'):summarize_primary(table('val'),'val_')
    if args.kind in ('main','all'):
        d=table('main')
        summarize_primary(d)
        if args.kind=='all':diagnostics(d)
