"""Conditional light-curve diagnostics with whole coarse bins."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parent/'fig'))
from plot_aligned_light_curves import DISTINCT, EPISODES, REPO, f, lib, plot_aligned


def coarse_grid(width_ms, step):
    # An even number of bins keeps the spline segments on the bin grid.
    size = 2*((width_ms+2*step-1)//(2*step))
    width = size*step
    spacings = [spacing for spacing in lib.SPACING_MS if step <= spacing <= width//2]
    return dict(support=size, pad=0, shifts=np.array([0]),
                nodes=[width//spacing for spacing in spacings],
                spacing_bins={width//spacing:spacing//step for spacing in spacings},
                scale=np.sqrt(width/768))


def distinct_diagnostics():
    _, index, files = lib.load_bank_metadata()
    pop = lib.load_population()
    cache = {}
    for path in sorted(DISTINCT.glob('top[12]_*_summary.json')):
        row = json.loads(path.read_text())
        names = row['earlier_grb'], row['later_grb']
        left,right = row['left_ms'], row['right_ms']
        base = lib.build_pair_data(*names,row['delay_days'],cache,index,files,
                                   bounds=(left,right,4))
        lag = row['shift_map_joint']*.004
        origins = np.array(base['peaks']) + [0,lag]
        for step in (16,32,64):
            grid = coarse_grid(right-left,step)
            dt = step/1000
            width = grid['support']*dt
            start = (left+right)/2000-width/2
            edges = start + dt*np.arange(grid['support']+1)
            on = []
            for name,origin,off in zip(names,origins,base['off']):
                live,counts = lib.bin_trigger(cache['bn'+name[3:]],edges+origin)
                assert np.all(live>0)
                assert not np.any((off['t']>=edges[0]+origin)&(off['t']<=edges[-1]+origin))
                on.append(dict(t=origin+(edges[1:]+edges[:-1])/2,E=live,N=counts))
            data = dict(base, on=on, grid=grid, dt=dt, left=start, right=start+width,
                        window=width)
            fit = lib.evaluate_joint(data,pop,H=41,R=35,bg_draws=2048,col_draws=512,seed=967)
            ratio = fit['r_map_joint']
            if step == 64:
                _, heights, _ = lib.conditional_profile(data,ratio,0,H=41)
                summed = lib.to_summed(data)
                plot_aligned(summed,lib.backgrounds(summed)[0],heights,0,ratio,origins,
                             ['Earlier burst','Later burst, scaled'],' / '.join(names),
                             '10–300',f'coarse_distinct_{row["rank"]}.pdf')
            yield result(row['event'],step,data,lag,ratio,fit['lnB_morph'],fit['lnB_col'])


def episode_diagnostics():
    event = 'GRB210812A'
    primary = f.load_raw(event)
    wide = f.wide_data(event)
    left,right,_ = primary['bounds']
    row = pd.read_csv(EPISODES/'results'/f'{event}_fit.csv').set_index('method').loc['joint']
    lag = row.delay-f.EVENTS[event]['delay']
    lag_ms = round(1000*lag)
    for step in (128,256,512):
        grid = coarse_grid(right-left,step)
        size = grid['support']
        start = (left+right-step*size)//2
        raw = dict(primary,dt=step/1000,grid=grid)
        for ep in (0,1):
            on = wide['on',ep]
            offset = wide['guard']+start+ep*lag_ms
            assert offset%2==0
            first,last = offset//2,(offset+step*size)//2
            assert 0 <= first < last <= len(on['t'])
            raw['on',ep] = dict(t=on['t'][first:last].reshape(size,-1).mean(axis=1),
                                a=on['a'][first:last].reshape(size,-1,6).sum(axis=1))
        data = f.make_data(event,raw,f.summed(f.groups))
        bg = f.backgrounds(data)
        band = f.compute_band(data['on'],bg,0,f.H,f.R,f.SMOOTH*grid['scale'],grid)
        avg = lambda a: logsumexp(a,axis=0)-np.log(len(grid['nodes']))
        L,U = avg(band['ZL']),avg(band['Z1'])+avg(band['Z2'])
        y = np.linspace(np.log(.1),np.log(2.),f.R)
        wL = (f.log_cell(y)-np.log(np.ptp(y)))[:,None]
        wU = np.zeros(1)
        i = (L+wL).argmax()
        ratio = np.exp(y[i])
        z = dict(d=data, H=f.H, R=f.R, smooth=f.SMOOTH*grid['scale'], bg=bg,
                 bands=[band], shifts=grid['shifts'], y=y, L=L, U=U,
                 event=event, shift_map=0)
        correction = f.average_background(z,wL,wU,seed=967)['delta']
        colour = f.colour_factor(z,raw,f.groups,wL,wU,[f.SIGMA_L,f.SIGMA_U],seed=5)
        ln_morph = logsumexp(L+wL)-logsumexp(U+wU)+correction
        ln_colour = f.lnB_col(colour,f.SIGMA_L,f.SIGMA_U)
        if step == 512:
            n = grid['nodes'][band['ZL'][:,i,0].argmax()]
            x = f.x_grid(f.H)
            prior = lib.markov_prior(n,x,z['smooth'],grid)
            segments = [lib.segment_loglik(on['N'][0],on['E'],bg[0][ep],n,x*x,
                                           [1.,ratio][ep],0,size,grid)
                        for ep,on in enumerate(data['on'])]
            heights = lib.modal_heights(lib.join(*segments),prior,x*x)
            plot_aligned(data,bg[0],heights,0,ratio,[0,row.delay],
                         ['Episode 1','Episode 2, scaled'],event,'12–294','coarse_grb210812a.pdf')
        yield result(event,step,data,lag,ratio,ln_morph,ln_colour)


def result(event,step,data,lag,ratio,ln_morph,ln_colour):
    return dict(event=event,bin_ms=step,window_s=data['window'],shift_s=lag,ratio=ratio,
                lnB_morph=ln_morph,lnB_colour=ln_colour,lnB_LC=ln_morph+ln_colour,
                B_LC=np.exp(ln_morph+ln_colour))


if __name__ == '__main__':
    rows = []
    for diagnostic in (distinct_diagnostics,episode_diagnostics):
        for row in diagnostic():
            print(row,flush=True)
            rows.append(row)
    pd.DataFrame(rows).to_csv(REPO/'paper'/'light_curve_binning_coarse.csv',index=False)
