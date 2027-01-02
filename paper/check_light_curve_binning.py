"""Refit the three main-text candidates using matched source windows and priors."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parent
DISTINCT = PAPER.parent/'short_grb_node_analysis'
EPISODES = PAPER.parent/'node_based_bayes_factor'/'six_candidates'
sys.path[:0] = [str(DISTINCT), str(EPISODES)]
import short_grb_lib as lib
import fitting as f


def check_grid(reference, test):
    a, b = reference['grid'], test['grid']
    assert a['nodes'] == b['nodes'] and a['scale'] == b['scale']
    for key in ['support', 'pad', 'shifts']:
        np.testing.assert_allclose(a[key]*reference['dt'], b[key]*test['dt'])
    for n in a['nodes']:
        np.testing.assert_allclose(lib.node_centres(n,a)*reference['dt'],
                                   lib.node_centres(n,b)*test['dt'])


def distinct_results():
    _, index, files = lib.load_bank_metadata()
    pop = lib.load_population()
    cache = {}
    for path in sorted(DISTINCT.glob('top[12]_*_summary.json')):
        saved = json.loads(path.read_text())
        bounds = saved['left_ms'], saved['right_ms'], saved['dt_ms']
        datasets = [lib.build_pair_data(saved['earlier_grb'], saved['later_grb'],
                                        saved['delay_days'], cache, index, files,
                                        dt=step/1000, bounds=bounds) for step in (2,4,8)]
        fine, base, coarse = datasets
        for data, step in zip(datasets, (2,4,8)):
            check_grid(base,data)
            data['off'] = base['off']
            factor = step//2
            for a,b in zip(fine['on'],data['on']):
                np.testing.assert_array_equal(a['N'].reshape(3,-1,factor).sum(axis=2),b['N'])
                np.testing.assert_allclose(a['E'].reshape(-1,factor).sum(axis=1),b['E'],atol=1e-10)
            fit = lib.evaluate_joint(data,pop,H=41,R=35,bg_draws=2048,col_draws=512,seed=967)
            lnB = fit['lnB_joint']
            if step == 4:
                np.testing.assert_allclose(lnB,saved['lnB_joint'],atol=1e-7,rtol=0)
            yield dict(event=saved['event'], bin_ms=step, window_s=data['window'],
                       shift_s=fit['shift_map_joint']*data['dt'], ratio=fit['r_map_joint'],
                       lnB_morph=fit['lnB_morph'], lnB_colour=fit['lnB_col'], lnB_LC=lnB,
                       B_LC=np.exp(lnB))


def episode_results():
    event = 'GRB210812A'
    base = f.load_raw(event)
    fine = f.load_raw(event,refine=2)
    left,right,base_ms = base['bounds']
    coarse = dict(base,dt=.064,grid=lib.physical_grid(right-left,.064,base_ms/1000))
    for ep in (0,1):
        on = base['on',ep]
        coarse['on',ep] = dict(t=on['t'].reshape(-1,2).mean(axis=1),
                               a=on['a'].reshape(-1,2,6).sum(axis=1))
    saved = pd.read_csv(EPISODES/'results'/f'{event}_fit.csv').set_index('method').loc['joint']
    for raw,step in zip((fine,base,coarse),(16,32,64)):
        check_grid(base,raw)
        for ep in (0,1):
            factor = step//16
            np.testing.assert_allclose(fine['on',ep]['a'].reshape(-1,factor,6).sum(axis=1),
                                       raw['on',ep]['a'],atol=1e-11)
            for key in ('t','a'):
                np.testing.assert_array_equal(base['off',ep][key],raw['off',ep][key])
        d = f.make_data(event,raw,f.summed(f.groups))
        fit = f.morphology(d,f.H,f.R)
        fit['event'] = event
        wL,wU = fit['wL'],fit['wU']
        bg = f.average_background(fit,wL,wU,seed=967)
        colour = f.colour_factor(fit,raw,f.groups,wL,wU,[f.SIGMA_L,f.SIGMA_U],seed=5)
        ln_morph = fit['lnB']+bg['delta']
        ln_colour = f.lnB_col(colour,f.SIGMA_L,f.SIGMA_U)
        lnB = ln_morph+ln_colour
        if step == 32:
            np.testing.assert_allclose(lnB,saved.lnB_LC,atol=1e-7,rtol=0)
        yield dict(event=event, bin_ms=step, window_s=d['window'],
                   shift_s=fit['shift_map']*d['dt'], ratio=fit['r_map'],
                   lnB_morph=ln_morph, lnB_colour=ln_colour, lnB_LC=lnB,
                   B_LC=np.exp(lnB))


if __name__ == '__main__':
    rows = []
    for diagnostic in (distinct_results,episode_results):
        for row in diagnostic():
            print(row,flush=True)
            rows.append(row)
    pd.DataFrame(rows).to_csv(PAPER/'light_curve_binning.csv',index=False)
