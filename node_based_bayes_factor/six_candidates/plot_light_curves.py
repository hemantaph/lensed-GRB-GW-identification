import numpy as np
import matplotlib.pyplot as plt
import fitting as f


def best_fit(event, row):
    raw = f.load_raw(event)
    d = f.make_data(event,raw,f.summed(f.groups))
    grid,dt = d['grid'],d['dt']
    shift = round((row.delay-d['delay0'])/dt)
    assert shift in grid['shifts'] and np.isclose(row.delay,d['delay0']+shift*dt)
    x = f.x_grid(f.H)
    bg = f.backgrounds(d)[0]
    best = -np.inf
    for n in grid['nodes']:
        prior = f.markov_prior(n,x,f.SMOOTH*grid['scale'],grid)
        edges = []
        for k,on in enumerate(d['on']):
            edges.append(f.segment_loglik(on['N'][0],on['E'],bg[k],n,x*x,
                         [1,row.ratio][k],[0,shift][k],grid['support'],grid))
        joint = f.join(*edges)
        score = f.forward(joint,prior)
        if score > best:
            best = score
            heights = f.modal_heights(joint,prior,x*x)
    return raw,d,bg,shift,heights


def plot_pair(event, row):
    raw,d,bg,shift,heights = best_fit(event,row)
    nodes, ratio = len(heights), row.ratio
    grid, dt = d['grid'], d['dt']
    names = [f'{event} · Episode 1', f'{event} · Episode 2']
    band = '12–294 keV'
    filename = f.HERE/'results'/'light_curves'/f'{event}.png'
    width = grid['support'] * dt
    fig, axes = plt.subplots(3, 2, figsize=(13, 7.7), sharex='col', layout='constrained')
    events = f.read_events(event)
    for k, on in enumerate(d['on']):
        centre = on['t'].mean()
        offset = [0, shift][k] * dt
        left, right = offset - width/2, offset + width/2
        # Include context outside the padded data used in the fit.
        half = grid['support'] // 2 + grid['pad'] + grid['support'] // 4
        fine = dt / 2
        edges = np.arange(-2*half, 2*half+1) * fine
        absolute = (f.EVENTS[event]['start'] + k*f.EVENTS[event]['delay']
                    + (raw['bounds'][0]+np.arange(-2*half,2*half+1)*round(fine*1000)
                       + grid['support']*round(fine*1000))/1000)
        bins = f.bin_events(events, absolute)
        exposure, counts = bins[:,0], bins[:,1:5].sum(1)
        start = grid['support'] // 2
        original = counts[start:-start].reshape(-1,2).sum(1)
        np.testing.assert_array_equal(original, on['N'][0])
        background = np.polyfit(on['t'] - centre, bg[k], 1)
        node_times = np.r_[left, left + dt*f.node_centres(nodes,grid), right]
        profile = np.r_[0., heights, 0.] * [1, ratio][k]
        origin = centre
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
        
        axes[0,k].set_title(names[k], weight='bold')
        low,high = np.array([ax.get_ylim() for ax in axes[:,k]]).T
        for ax in axes[:,k]:
            ax.set_ylim(min(low), max(high)*1.12)
    fig.supylabel(r'Net rate (counts s$^{-1}$ det$^{-1}$)', fontsize=11)
    for ax in axes[-1]:
        ax.set_xlabel('Time since trigger (s)', fontsize=11)
    from matplotlib.lines import Line2D
    handles = axes[0,0].get_legend_handles_labels()[0]
    handles.extend([Line2D([],[], ls='--', color='#214961', label='Source window'),
                    Line2D([],[], ls=':', color='#66798a', label='Padded fit limits')])

    fig.legend(handles=handles, loc='outside lower center', ncol=len(handles), frameon=False)
    alignment = f"delay {row.delay:.3f} s" 
    fig.suptitle(f'{band}    ·    window {width:g} s    ·    {nodes} nodes    ·    ratio {ratio:.3f}    ·    {alignment}', fontsize=12)
    filename.parent.mkdir(exist_ok=True)
    fig.savefig(filename, dpi=155, bbox_inches='tight')
    return fig
