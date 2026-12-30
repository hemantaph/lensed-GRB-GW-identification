"""Reproduce the six observed pilot scores, then halve the time bins."""
import contextlib
import io
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
import fitting as f


def score(event, raw):
    z = f.morphology(f.make_data(event, raw, f.summed(f.groups)), 25, 21)
    z['event'] = event
    with contextlib.redirect_stdout(io.StringIO()):
        bg = f.average_background(z, z['wL'], z['wU'], draws=512, seed=1967)
    colour = f.colour_factor(z, raw, f.groups, z['wL'], z['wU'],
                             [f.SIGMA_L, f.SIGMA_U], seed=1968, N_COL=128)
    return z['lnB'] + bg['delta'] + f.lnB_col(colour, f.SIGMA_L, f.SIGMA_U)


def check(event):
    coarse, fine = f.load_raw(event), f.load_raw(event, refine=2)
    for ep in (0, 1):
        rebinned = fine['on',ep]['a'].reshape(-1,2,6).sum(1)
        np.testing.assert_allclose(rebinned, coarse['on',ep]['a'], atol=1e-12)
    a, b = [f.make_data(event, raw, f.groups) for raw in (coarse, fine)]
    np.testing.assert_allclose(a['grid']['shifts']*a['dt'], b['grid']['shifts']*b['dt'])
    np.testing.assert_allclose(a['window']/np.array(a['grid']['nodes']),
                               b['window']/np.array(b['grid']['nodes']))
    old = pd.read_csv(f.HERE/'results'/f'{event}_pilot.csv').query("kind == 'data'").iloc[0]
    baseline = score(event, coarse)
    np.testing.assert_allclose(baseline, old.joint, atol=1e-8, rtol=0)
    return dict(event=event, window_s=a['window'], dt_ms=a['dt']*1000,
                lnB_light=baseline, half_dt_ms=b['dt']*1000, lnB_light_half_dt=score(event,fine))


if __name__ == '__main__':
    with parallel_config(backend='loky', inner_max_num_threads=1):
        rows = Parallel(n_jobs=2)(delayed(check)(event) for event in f.targets)
    results = pd.DataFrame(rows)
    results.to_csv(f.HERE/'results/binning_check.csv', index=False)
    print(results.to_string(index=False))
