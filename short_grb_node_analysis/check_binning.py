"""Rebin common photons and repeat independent selection on two noise realizations."""
import numpy as np
import pandas as pd
import short_grb_lib as lib
from joblib import Parallel, delayed, parallel_config


def check():
    _,idx,files = lib.load_bank_metadata()
    pairs = pd.read_csv('all_candidates_joint_results.csv',float_precision='round_trip')
    row = pairs.query("earlier_grb == 'GRB220730659' and later_grb == 'GRB220820998'").iloc[0]
    cache = {}
    def data(dt, bounds=None, width=None):
        return lib.build_pair_data(row.earlier_grb,row.later_grb,row.delay_days,cache,idx,files,
                                   dt=dt,bounds=bounds,window=width)

    # The same background intervals, counts and exposure are used at every resolution.
    base = data(.002,width=1.536)
    donor = lib.build_pair_data('GRB140511095','GRB140619490',0,cache,idx,files,dt=.002)
    first, second = [lib.fit_independent_3band(base,ep) for ep in (0,1)]
    unrelated = lib.fit_independent_3band(donor,0)
    trials = {'observed':base}
    for label,pulse in [('copy',None),('donor',unrelated)]:
        trials[label] = lib.make_synthetic_pair(base,first,second,pulse,.002,seed=41000)
    pop = lib.load_population()

    def crop(label,dt,bounds,width=None):
        d = data(dt,bounds,width)
        d['off'] = base['off']
        factor = round(dt/.002)
        for ep,on in enumerate(d['on']):
            full = trials[label]['on'][ep]
            size = len(on['t'])
            start = round((on['t'][0]-dt/2-full['t'][0]+.001)/.002)
            assert start >= 0 and start+factor*size <= len(full['t'])
            sl = slice(start,start+factor*size)
            counts = full['N'][:,sl].reshape(3,size,factor).sum(-1)
            if label == 'observed':
                np.testing.assert_array_equal(counts,on['N'])
            np.testing.assert_allclose(full['E'][sl].reshape(size,factor).sum(1),on['E'],atol=1e-10)
            on['N'] = counts
        return d

    intervals = base['intervals']
    left = 8*int(np.floor((intervals[:,0].min()*1000-250)/8))
    right = 8*int(np.ceil((intervals[:,1].max()*1000+250)/8))
    right += (left-right)%16
    selected = {}
    for label in trials:
        wide = crop(label,.004,(left,right,4))
        selected[label] = lib.common_window(lib.locate_pair(wide))
    def fit(label,dt,width):
        bounds = selected[label]
        d = crop(label,dt,bounds,width)
        r = lib.evaluate_joint(d,pop)
        return dict(case=label,dt_ms=round(dt*1000),window_s=d['window'],selected=width is None,
                    left=d['left'],right=d['right'],shift_ms=round(dt*1000*r['shift_map_joint']),
                    ln_morph=r['lnB_morph'],ln_colour=r['lnB_col'],BLU_light=np.exp(r['lnB_joint']),
                    OLU=row.OLU_time_sky*np.exp(r['lnB_joint']),ess_bg=r['ess_bg_joint'],ess_colour=r['ess_col'])
    with parallel_config(backend='loky',inner_max_num_threads=1):
        rows = Parallel(n_jobs=2)(delayed(fit)(label,dt,width) for label in trials
                 for dt,width in [(.002,None),(.004,None),(.008,None),(.004,.512),(.004,.768),(.004,1.536)]
                 if width is None or width*1000 >= selected[label][1]-selected[label][0])
    return pd.DataFrame(rows)


if __name__ == '__main__':
    results = check()
    results.to_csv('binning_check.csv',index=False)
    print(results.to_string(index=False))
