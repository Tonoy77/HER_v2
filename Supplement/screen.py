"""Replay selections from frozen scores and distances. Outputs are retrospective costs."""
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
def r(name):return pd.read_csv(root/(name+'.csv'))
s=r('systems').set_index('system')
x=pd.concat([r('train'),r('test')])
assert len(x)==364 and x.job.is_unique
assert (x.groupby('system').size()==4).all()
assert not set(r('train').composition_unordered)&set(r('test').composition_unordered)
assert np.allclose(x.set_index("job").dE_H_eV.sort_index(),r("raw_H").set_index('job').dE.sort_index(),atol=2e-6)
for name,g in x.groupby('system'):
    row=s.loc[name]
    order=g.sort_values('dE_mean3')
    replace=(row.d12<.5 and row.d13>=.5)
    picks=order.iloc[[0,2 if replace else 1]]
    assert set(picks.job)=={row['first'],row.second},name
    assert abs(picks.dE_H_eV.min()+.24-row.two_proxy)<1e-5
    assert abs(picks.dE_H_eV.min()-g.dE_H_eV.min()-row.diverse)<1e-5
for cohort,g in s.groupby('batch'):
    print(cohort,len(g),'exact',sum(g.diverse<1e-8),'near',sum(g.diverse<=.05))
    for w in [.10,.15,.20,.25,.30]:
        v=g.two_proxy.abs()<=w
        print('window',w,'verify',sum(v),'H starts',2*(len(g)+sum(v)),'known hits retained',sum(v&(g.dG_min.abs()<=.10)))
core=s.query("batch=='Bench304'")
assert sum(core.diverse<=.05)==69 and sum(core.diverse<1e-8)==59
for t in r('shortlist').iloc[1:].itertuples():
    v=core.two_proxy.abs()<=t.proxy_window
    assert sum(v)==t.verify and sum(v&(core.dG_min.abs()<=.10))==t.baseline8
print('All checks passed.')
