"""Matched bin and window checks for GRB220730659 / GRB220820998."""
import numpy as np
import pandas as pd
import short_grb_lib as lib
from joblib import Parallel, delayed, parallel_config


def check():
    _, idx, files = lib.load_bank_metadata()
    pair = pd.read_csv('all_candidates_joint_results.csv', float_precision='round_trip')
    row = pair.query("earlier_grb == 'GRB220730659' and later_grb == 'GRB220820998'").iloc[0]
    cache = {}
    def data(dt, width):
        return lib.build_pair_data(row.earlier_grb, row.later_grb, row.delay_days,
                                   cache, idx, files, dt=dt, window=width)

    # Draw one realization at 2 ms. Crop and sum the same counts in every fit.
    base = data(.002, 1.536)
    donor = lib.build_pair_data('GRB140511095', 'GRB140619490', 0, cache, idx, files, dt=.002)
    first, second = [lib.fit_independent_3band(base, ep) for ep in (0, 1)]
    unrelated = lib.fit_independent_3band(donor, 0)
    trials = {'observed': base}
    for label, pulse in [('copy', None), ('donor', unrelated)]:
        trials[label] = lib.make_synthetic_pair(base, first, second, pulse, .002, seed=41000)
    pop = lib.load_population()

    def fit(label, dt, width):
        d = data(dt, width)
        d['off'] = base['off']
        factor = round(dt/.002)
        for ep, on in enumerate(d['on']):
            full = trials[label]['on'][ep]
            size = len(on['t'])
            start = (len(full['t']) - factor*size)//2
            sl = slice(start, start + factor*size)
            counts = full['N'][:,sl].reshape(3,size,factor).sum(-1)
            if label == 'observed':
                np.testing.assert_array_equal(counts, on['N'])
            np.testing.assert_allclose(full['E'][sl].reshape(size,factor).sum(1), on['E'], atol=1e-10)
            on['N'] = counts
        r = lib.evaluate_joint(d, pop)
        return dict(case=label, dt_ms=round(dt*1000), window_s=width,
                    shift_ms=round(dt*1000*r['shift_map_joint']), ln_morph=r['lnB_morph'],
                    ln_colour=r['lnB_col'], BLU_light=np.exp(r['lnB_joint']),
                    OLU=row.OLU_time_sky*np.exp(r['lnB_joint']),
                    ess_bg=r['ess_bg_joint'], ess_colour=r['ess_col'])

    width = data(.004, None)["window"]
    settings = [(.002,width), (.004,width), (.008,width), (.004,.512), (.004,.768), (.004,1.536)]
    with parallel_config(backend='loky', inner_max_num_threads=1):
        rows = Parallel(n_jobs=3)(delayed(fit)(label, dt, width)
                                  for label in trials for dt, width in settings)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    results = check()
    results.to_csv('binning_check.csv', index=False)
    print(results.to_string(index=False))
