"""Extend the GRB 210812A paired donor test with additional single-trigger episodes."""
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd

import common
import fitting as f
from run_additional_gbm import build_tte_off_source
import run_batse_grb950830 as bat
from run_grb950830_controls import build_wide_batse, fit_batse_templates

EVENT = 'GRB210812A'
OUT = Path(__file__).resolve().parent/'results'


def gbm_templates():
    _, events = common.read_gbm_trigger_tte('bn201104001',['n3','n4','n6','n7','n8'])
    off = build_tte_off_source(events,[(-40.,-5.),(65.,110.)],bin_s=.5)
    grid = f.shared.physical_grid(2752,.016)
    grid.update(pad=0,shifts=np.array([0]))
    data = dict(grid=grid,dt=.016,on=[],off=[off]*3,bands=common.GBM_BAND_NAMES)
    for start in (-.1,2.7,5.5):
        edges = start+.016*np.arange(173)
        E,N = common.bin_gbm_events(events,edges)
        assert np.all(E>0)
        data['on'].append(dict(t=(edges[:-1]+edges[1:])/2,E=E,N=N))
    bg = [[f.fit_background(off,on['t'],band)[0] for on in data['on']] for band in range(3)]
    return {('GRB201104A',i):np.repeat([f.independent_fit('GRB201104A',i,b,{'GRB201104A':data},{'GRB201104A':bg})
                                       for b in range(3)],8,axis=1)
            for i in range(3)}


def report(scores):
    observed = scores[scores.kind=='data'].iloc[0]
    rows = []
    for name, subset in [('GBM',scores[~scores.donor.str.startswith('GRB950830')]),
                         ('GBM + BATSE',scores)]:
        copies = subset[subset.kind=='copy'].set_index('seed').sort_index()
        donors = subset[subset.kind=='donor'].set_index('seed').sort_index()
        assert copies.donor.equals(donors.donor)
        assert donors.donor.is_unique
        for method in ['joint','multiband']:
            above = donors[method]>=observed[method]
            retained = donors.retained>=.8
            rows.append(dict(pool=name,method=method,observed=observed[method],
                             copy_median=copies[method].median(),donor_median=donors[method].median(),
                             copy_wins=int((copies[method]>donors[method]).sum()),
                             false_alarms=int(above.sum()),trials=len(donors),
                             retained_trials=int(retained.sum()),
                             retained_false_alarms=int((above&retained).sum())))
        print(name,rows[-2:],flush=True)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    original = pd.read_csv(f.HERE/'results'/f'{EVENT}_pilot.csv',float_precision='round_trip')
    assert len(original)==21 and sum(original.kind=='donor')==10
    wide, templates = f.prepare()
    extra = gbm_templates()
    photons = bat.load_batse_3770_photons()
    for i,template in enumerate(fit_batse_templates(build_wide_batse(photons,bat.LAD_TO_NAI_AREA),72.)):
        extra['GRB950830',i] = template
    templates.update(extra)
    names = {f'{event} ep{ep+1}' for event,ep in extra}
    trials = [trial for trial in f.trials(EVENT,(wide,templates)) if trial[1] in names]
    assert len(trials)==10
    with parallel_config(backend='loky',inner_max_num_threads=1):
        added = Parallel(n_jobs=5,verbose=5)(delayed(f.pilot_fit)(EVENT,*trial) for trial in trials)
    scores = pd.concat([original,pd.DataFrame(added)],ignore_index=True)
    report(scores).to_csv(OUT/f'{EVENT}_expanded_false_alarms.csv',index=False)
    scores.to_csv(OUT/f'{EVENT}_expanded_pilot.csv',index=False)
