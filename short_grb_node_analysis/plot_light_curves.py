"""Inspect the joint lensing fit at three resolutions, using the same TTE photons."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import short_grb_lib as sgl


def plot_pair(data, cache, ratio, shift, H, filename, scores=None):
    """Fit the conditional shared profile using the saved posterior ratio and offset."""
    d = sgl.to_summed(data)
    grid, dt = d['grid'], d['dt']
    names = [d['earlier'], d['later']]
    band = '10–300 keV'
    bg = sgl.backgrounds(d)[0]
    x = sgl.x_grid(H)
    logz, modes = [], []
    for n in grid['nodes']:
        prior = sgl.markov_prior(n, x, sgl.SMOOTH * grid['scale'], grid)
        segments = []
        for k, on in enumerate(d['on']):
            segments.append(sgl.segment_loglik(on['N'][0], on['E'], bg[k], n, x*x,
                                               [1,ratio][k], [0,shift][k], grid['support'], grid))
        joint = sgl.join(*segments)
        logz.append(sgl.forward(joint, prior))
        modes.append(sgl.modal_heights(joint, prior, x*x))
    if scores is not None:
        np.testing.assert_allclose(logz, scores, rtol=0, atol=1e-8)
    best = np.argmax(logz)
    nodes, heights = grid['nodes'][best], modes[best]
    width = grid['support'] * dt
    fig, axes = plt.subplots(3, 2, figsize=(13, 7.7), sharex='col', layout='constrained')

    for k, on in enumerate(d['on']):
        centre = d['peaks'][k] + (d['left'] + d['right'])/2
        offset = [0, shift][k] * dt
        left, right = offset - width/2, offset + width/2
        # Include context outside the padded data used in the fit.
        half = grid['support'] // 2 + grid['pad'] + max(grid['support'] // 4, 100)
        fine = dt / 2
        edges = np.arange(-2*half, 2*half+1) * fine
        absolute = d['peaks'][k] + d['left'] + (np.arange(-2*half,2*half+1) + grid['support'])*fine
        bn = 'bn' + names[k][3:]
        tr = cache[bn]
        exposure, rates = sgl.bin_trigger(tr, absolute)
        counts = rates.sum(0)
        start = 2*half - grid['support'] - 2*grid['pad']
        original = counts[start:-start].reshape(-1,2).sum(1)
        np.testing.assert_array_equal(original, on['N'][0])
        background = np.polyfit(on['t'] - centre, bg[k], 1)
        node_times = np.r_[left, left + dt*sgl.node_centres(nodes, grid), right]
        profile = np.r_[0., heights, 0.] * [1, ratio][k]
        origin = centre - d['peaks'][k]
        np.testing.assert_allclose(np.interp(on['t'] - centre, node_times, profile),
                                   [1,ratio][k]*sgl.spline(heights, [0,shift][k], grid), atol=1e-7)
        for m, factor in enumerate([1, 2, 4]):
            ax = axes[m,k]
            e = edges[::factor]
            t = (e[1:] + e[:-1])/2
            live = exposure.reshape(-1,factor).sum(1)
            net = counts.reshape(-1,factor).sum(1) / np.where(live > 0, live, np.nan) - np.polyval(background,t)
            for l, h in [(edges[0], left), (right, edges[-1])]:
                ax.axvspan(l+origin, h+origin, color='#edf1f5')
            for b in (left,right):
                ax.axvline(b+origin, color='#214961', ls='--', lw=1)
            for b in (-width/2-grid['pad']*dt, width/2+grid['pad']*dt):
                ax.axvline(b+origin, color='#66798a', ls=':', lw=1)
            ax.axhline(0, color='0.5', lw=.6)
            ax.stairs(net, e+origin, baseline=None, color='#476c90', lw=.77, label='GBM data')
            ax.plot(node_times+origin, profile, color='#c4400f', lw=1.9, label='Shared fit')
            ax.set_xlim(edges[0]+origin,edges[-1]+origin)
            label = f'{factor*fine*1000:g} ms' + ('  ·  fit bins' if m == 1 else '')
            ax.text(.015,.94,label,transform=ax.transAxes, va='top',fontsize=9,weight='bold',color='#203956',bbox=dict(facecolor='white',edgecolor='none',alpha=.85))
            ax.spines[['top','right']].set_visible(False)
            lo = tr['t90_start'] - d['peaks'][k]
            ax.plot([lo, lo+tr['t90']], [.965,.965], transform=ax.get_xaxis_transform(), lw=3, color='#008477')
        axes[0,k].set_title(names[k], weight='bold')
        low,high = np.array([ax.get_ylim() for ax in axes[:,k]]).T
        for ax in axes[:,k]:
            ax.set_ylim(min(low), max(high)*1.12)
    fig.supylabel(r'Net rate (counts s$^{-1}$ det$^{-1}$)', fontsize=11)
    for ax in axes[-1]:
        ax.set_xlabel('Time from each reference peak (s)', fontsize=11)
    handles = axes[0,0].get_legend_handles_labels()[0]
    handles.extend([Line2D([],[], ls='--', color='#214961', label='Source window'),
                    Line2D([],[], ls=':', color='#66798a', label='Padded fit limits')])
    handles.append(Line2D([],[], color='#008477', lw=3, label='Catalogue T90'))
    fig.legend(handles=handles, loc='outside lower center', ncol=len(handles), frameon=False)
    alignment = f'offset {shift*dt*1000:+.0f} ms'
    fig.suptitle(f'{band}    ·    window {width:.3f} s    ·    {nodes} nodes    ·    ratio {ratio:.3f}    ·    {alignment}', fontsize=12)
    filename.parent.mkdir(exist_ok=True)
    fig.savefig(filename, dpi=145, bbox_inches='tight')

    return fig


def render(row, idx, tte, folder):
    cache = {}
    d = sgl.build_pair_data(row.earlier_grb, row.later_grb, row.delay_days, cache, idx, tte)
    np.testing.assert_allclose([1000*d['left'],1000*d['right'],1000*d['dt']],
                               [row.left_ms,row.right_ms,row.dt_ms])
    name = f'{row.earlier_grb}_{row.later_grb}'
    ratio, shift, H = row.r_map_joint, int(row.shift_map_joint), 33
    refined = folder.parent / f'top{row.rank}_{name}_summary.json'
    if refined.exists():
        values = json.loads(refined.read_text())
        np.testing.assert_allclose([values['left_ms'],values['right_ms']],[row.left_ms,row.right_ms])
        ratio,shift,H = values['r_map_joint'],values['shift_map_joint'],41
    fig = plot_pair(d,cache,ratio,shift,H,folder/f'{name}.png')
    plt.close(fig)


def write_index(pairs, folder):
    lines = ['# Joint light-curve fits', '',
             'The middle row shows the fitted bins. The other rows rebin the same photons with the fit held fixed. Dashed lines mark the shifted source interval. Dotted lines mark the padded likelihood limits. The grey background outside those limits provides context only.', '',
             'Independent broadband fits select a common interval for each pair. The first five plots use refined fits. Times below are relative to the reference peaks before the fitted shift.', '']
    for r in pairs.itertuples():
        name = f'{r.earlier_grb}_{r.later_grb}.png'
        lines.extend([f'## {r.rank}. {r.event}', '',
                      f'{r.left_ms:+g} to {r.right_ms:+g} ms, {r.dt_ms:g} ms bins', '',
                      f'![{r.event}]({name})', ''])
    (folder/'README.md').write_text(chr(10).join(lines))


if __name__ == '__main__':
    from joblib import Parallel, delayed, parallel_config
    _, idx, tte = sgl.load_bank_metadata()
    pairs = pd.read_csv('all_candidates_joint_results.csv', float_precision='round_trip')
    folder = Path('light_curves')
    with parallel_config(backend='loky', inner_max_num_threads=1):
        Parallel(n_jobs=3)(delayed(render)(row, idx, tte, folder) for row in pairs.itertuples())
    write_index(pairs, folder)
