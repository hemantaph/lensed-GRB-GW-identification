"""Three-band fit plots and matched donor tests for the main-text candidates."""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_aligned_light_curves import HERE, DISTINCT, EPISODES, BLUE, ORANGE, lib, f


def plot_bands(event, data, bg, x, smooth, shift, ratio, origins, band_names, filename):
    grid, dt = data['grid'], data['dt']
    start = data['on'][0]['t'][grid['pad']]-dt/2-origins[0]
    width = grid['support']*dt
    fig, panels = plt.subplots(3,2,figsize=(6.4,5.0),sharex=True,width_ratios=[2.2,1],
                               layout='constrained')
    for b,(ax,res) in enumerate(panels):
        best = -np.inf
        for n in grid['nodes']:
            prior = lib.markov_prior(n,x,smooth*grid['scale'],grid)
            segments = [lib.segment_loglik(on['N'][b],on['E'],bg[b][i],n,x*x,
                                           [1.,ratio][i],i*shift,grid['support'],grid)
                        for i,on in enumerate(data['on'])]
            joined = lib.join(*segments)
            score = lib.forward(joined,prior)
            if score > best:
                best = score
                heights = lib.modal_heights(joined,prior,x*x)
        t_nodes = start+np.r_[0.,dt*lib.node_centres(len(heights),grid),width]
        profile = np.r_[0.,heights,0.]
        for i,(on,color,scale) in enumerate(zip(data['on'],[BLUE,ORANGE],[1.,ratio])):
            t = on['t']-origins[i]
            edges = np.r_[t-dt/2,t[-1]+dt/2]
            model = scale*lib.spline(heights,i*shift,grid)
            np.testing.assert_allclose(model/scale,np.interp(t,t_nodes,profile),atol=1e-7)
            expected = on['E']*(bg[b][i]+model)
            ax.stairs((on['N'][b]/on['E']-bg[b][i])/scale,edges,baseline=None,color=color,lw=.7,
                      label=['First','Second, scaled'][i])
            res.stairs((on['N'][b]-expected)/np.sqrt(expected),edges,baseline=None,color=color,lw=.65)
        ax.plot(t_nodes,profile,color='black',lw=1.25,label='Shared fit')
        for panel in (ax,res):
            panel.axhline(0,color='.6',lw=.5,zorder=0)
            for edge in (start,start+width):
                panel.axvline(edge,color='.55',ls='--',lw=.65)
            panel.tick_params(direction='in',labelsize=8)
        res.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.set_title(f'{band_names[b]}  ·  {len(heights)} nodes',loc='left',fontsize=9)
    panels[0,1].set_title('Pearson residual',fontsize=9)
    panels[0,0].legend(loc='upper center',ncol=3,frameon=False,fontsize=8,
                       handlelength=1.4,columnspacing=1.1)
    low,high = panels[0,0].get_ylim()
    panels[0,0].set_ylim(low,high+.24*(high-low))
    fig.suptitle(f'{event}  ·  {dt*1000:g} ms',x=.04,ha='left',fontsize=10,weight='bold')
    fig.supylabel('Net rate (counts/s/detector)')
    fig.supxlabel('Aligned time (s)')
    fig.savefig(HERE/filename)
    plt.close(fig)


def distinct_followup(rank, plots_only=False):
    saved = json.loads(next(DISTINCT.glob(f'top{rank}_*_summary.json')).read_text())
    other = json.loads(next(DISTINCT.glob(f'top{3-rank}_*_summary.json')).read_text())
    excluded = {row[key] for row in (saved,other) for key in ['earlier_grb','later_grb']}
    _, index, files = lib.load_bank_metadata()
    cache = {}
    def pair(row):
        return lib.build_pair_data(row['earlier_grb'],row['later_grb'],row['delay_days'],
                                   cache,index,files,bounds=(int(row['left_ms']),
                                   int(row['right_ms']),int(row['dt_ms'])))
    data = pair(saved)
    result_path = HERE.parent/f'distinct_{rank}_followup.csv'
    if plots_only:
        summary = pd.read_csv(result_path).iloc[0]
        shift = round(summary['shift_ms']/1000/data['dt'])
        plot_bands(saved['event'],data,lib.backgrounds(data),lib.x_grid(41),lib.SMOOTH,
                   shift,summary['ratio'],np.array(data['peaks'])+[0.,shift*data['dt']],
                   lib.BAND_NAMES,f'multiband_distinct_{rank}.pdf')
        return
    pop = lib.load_population()
    full = lib.analyse_bands(data,pop,H=41,R=35)
    correction = lib.average_background(full,full['wL_pop'],full['wU'],draws=2048,seed=968)
    ln_multi = full['lnB_pop']+correction['delta']
    ratio,shift = full['r_map'],full['shift_map']
    plot_bands(saved['event'],data,full['bg'],lib.x_grid(41),lib.SMOOTH,shift,ratio,
               np.array(data['peaks'])+[0.,shift*data['dt']],lib.BAND_NAMES,
               f'multiband_distinct_{rank}.pdf')
    print('Full multiband',saved['event'],ln_multi,flush=True)

    def pilot(d):
        joint = lib.evaluate_joint(d,pop,H=25,R=21,bg_draws=512,col_draws=128,seed=967)
        multi = lib.evaluate_multiband(d,pop,H=25,R=21,bg_draws=512,seed=968,run_ml=False)
        return np.array([joint['lnB_joint'],multi['lnB_multi']])
    observed = pilot(data)
    first,second = [lib.fit_independent_3band(data,ep) for ep in (0,1)]
    candidates = pd.read_csv(DISTINCT/'all_candidates_joint_results.csv',float_precision='round_trip')
    candidates['width_difference'] = abs(candidates.window_s-data['window'])
    donors = candidates.sort_values(['width_difference','rank']).drop_duplicates('earlier_grb')
    donors = donors[~donors.earlier_grb.isin(excluded)].head(10)
    assert len(donors)==10
    trials = []
    for i,(_,row) in enumerate(donors.iterrows()):
        donor = pair(row)
        template = lib.fit_independent_3band(donor,0)
        synthetic = lib.make_synthetic_pair(data,first,second,template,donor['dt'],seed=8670+i)
        values = pilot(synthetic)
        trials.append(dict(donor=row.earlier_grb,lnB_joint=values[0],lnB_multiband=values[1]))
        print(trials[-1],flush=True)
    pd.DataFrame(trials).to_csv(HERE.parent/f'distinct_{rank}_donor_scores.csv',index=False)
    values = np.array([[trial['lnB_joint'],trial['lnB_multiband']] for trial in trials])
    summary = dict(event=saved['event'],joint_B=float(np.exp(saved['lnB_joint'])),
                   multi_B=float(np.exp(ln_multi)),multi_lnB=float(ln_multi),
                   multi_OLU=float(saved['OLU_time_sky']*np.exp(ln_multi)),
                   observed_joint=float(observed[0]),observed_multi=float(observed[1]),
                   exceeds_joint=int((values[:,0]>=observed[0]).sum()),
                   exceeds_multi=int((values[:,1]>=observed[1]).sum()),trials=len(donors),
                   ratio=float(ratio),shift_ms=float(1000*data['dt']*shift))
    pd.DataFrame([summary]).to_csv(result_path,index=False)


def episode_followup():
    event = 'GRB210812A'
    row = pd.read_csv(EPISODES/'results'/f'{event}_fit.csv').set_index('method').loc['multiband']
    raw = f.load_raw(event)
    data = f.make_data(event,raw,f.groups)
    shift = round((row.delay-data['delay0'])/data['dt'])
    assert shift in data['grid']['shifts'] and np.isclose(row.delay,data['delay0']+shift*data['dt'])
    plot_bands(event,data,f.backgrounds(data),f.x_grid(f.H),f.SMOOTH,shift,row.ratio,
               [0.,row.delay],data['bands'],'multiband_grb210812a.pdf')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate',choices=['1','2','210812A'])
    parser.add_argument('--plots-only',action='store_true')
    args = parser.parse_args()
    if args.candidate=='210812A':
        episode_followup()
    else:
        distinct_followup(int(args.candidate),args.plots_only)
