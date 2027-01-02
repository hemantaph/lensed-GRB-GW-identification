"""Render the shared broadband fits used in the manuscript."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DISTINCT = REPO / 'short_grb_node_analysis'
EPISODES = REPO / 'node_based_bayes_factor' / 'six_candidates'
sys.path[:0] = [str(EPISODES), str(DISTINCT)]
import short_grb_lib as lib
import fitting as f
from plot_light_curves import best_fit

BLUE, ORANGE = '#2166ac', '#cc580c'
plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.linewidth': .7})


def node_scores(data, bg, shift, ratio, x, smooth):
    grid = data['grid']
    scores = []
    for n in grid['nodes']:
        prior = lib.markov_prior(n, x, smooth*grid['scale'], grid)
        segments = [
            lib.segment_loglik(on['N'][0], on['E'], bg[i], n, x*x,
                               [1.,ratio][i], i*shift, grid['support'], grid)
            for i,on in enumerate(data['on'])
        ]
        scores.append(lib.forward(lib.join(*segments), prior))
    return np.asarray(scores)


def plot_aligned(data, bg, heights, shift, ratio, origins, labels, title, band, output,
                 scores=None, annotation=None):
    dt, grid = data['dt'], data['grid']
    local_start = data['on'][0]['t'][grid['pad']] - dt/2 - origins[0]
    local_end = local_start + dt*grid['support']
    node_times = local_start + dt*lib.node_centres(len(heights), grid)
    main_text = output.startswith(('main_', 'coarse_'))
    fig = plt.figure(figsize=(6.4, 3.45 if main_text else 2.55), layout='constrained')
    layout = fig.add_gridspec(2, 2 if scores is not None else 1,
                              width_ratios=[3.9, 1.2] if scores is not None else [1],
                              height_ratios=[3.65 if main_text else 2.2, 1])
    ax = fig.add_subplot(layout[0,0])
    residual = fig.add_subplot(layout[1,0], sharex=ax)
    ax.tick_params(labelbottom=False)
    for i, (on, color, scale) in enumerate(zip(data['on'], [BLUE, ORANGE], [1., ratio])):
        t = on['t'] - origins[i]
        edges = np.r_[t-dt/2, t[-1]+dt/2]
        model = scale*lib.spline(heights, i*shift, grid)
        aligned = np.interp(t, np.r_[local_start, node_times, local_end], np.r_[0., heights, 0.])
        np.testing.assert_allclose(model/scale, aligned, atol=1e-7)
        counts, exposure = on['N'][0], on['E']
        expected = exposure*(bg[i]+model)
        ax.stairs((counts/exposure-bg[i])/scale, edges,
                  baseline=None, lw=.8, color=color, label=labels[i])
        assert np.all(expected > 0)
        residual.stairs((counts-expected)/np.sqrt(expected), edges,
                        baseline=None, lw=.68, color=color)
    ax.plot(np.r_[local_start, node_times, local_end], np.r_[0., heights, 0.],
            color='#171717', lw=1.35, label='Shared fit')
    for panel in (ax, residual):
        panel.axhline(0, color='0.55', lw=.55, zorder=0)
        for boundary in (local_start, local_end):
            panel.axvline(boundary, color='0.48', ls='--', lw=.7, zorder=0)
        panel.tick_params(direction='in')
    ax.set_ylabel('Net rate\n(counts/s/detector)')
    residual.set_ylabel('Residual')
    residual.set_xlabel('Aligned time (s)')
    if scores is None:
        ax.set_title(title, loc='left', fontsize=10, weight='bold')
        ax.set_title(f'{band} keV  ·  {dt*1000:g} ms bins', loc='right', fontsize=8)
    else:
        fig.suptitle(f'{title}    ·    {band} keV    ·    {dt*1000:g} ms bins',
                     x=.04, ha='left', fontsize=10, weight='bold')
        evidence = fig.add_subplot(layout[0,1])
        nodes = np.array(grid['nodes'])
        best = scores.argmax()
        assert nodes[best] == len(heights)
        relative = scores-scores[best]
        evidence.plot(nodes, relative, 'o-', ms=3, lw=.7, color='#333333')
        evidence.scatter(nodes[best],0,s=20,color=ORANGE,zorder=3)
        evidence.set_xlabel('Node count')
        evidence.set_ylabel(r'$\ln Z_n-\max_n\ln Z_n$')
        evidence.set_title(f'Selected nodes: {nodes[best]}', fontsize=8)
        evidence.set_xscale('log', base=2)
        ticks = np.unique([nodes.min(),nodes[best],nodes.max()])
        evidence.set_xticks(ticks, labels=[str(n) for n in ticks])
        evidence.minorticks_off()
        evidence.tick_params(labelsize=8,direction='in')
        if annotation is not None:
            note = fig.add_subplot(layout[1,1])
            note.axis('off')
            bayes, false_alarms, trials = annotation
            note.text(.5,.9,rf'$\mathcal{{B}}_{{\rm LC}}={bayes:.2f}$'
                      + f'\nDonor false alarms\n{false_alarms}/{trials}',
                      ha='center',va='top',fontsize=8,transform=note.transAxes)
    ax.legend(ncol=3, fontsize=8, frameon=False, loc='upper center',
              handlelength=1.5, columnspacing=1.1)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + .31*(hi-lo))
    fig.savefig(HERE/output)
    plt.close(fig)


def distinct_pairs(main_only=False):
    _, index, files = lib.load_bank_metadata()
    cache = {}
    for summary in sorted(DISTINCT.glob('top[1-5]_*_summary.json')):
        row = json.loads(summary.read_text())
        if main_only and row['rank'] > 2:
            continue
        names = [row['earlier_grb'], row['later_grb']]
        bounds = row['left_ms'], row['right_ms'], row['dt_ms']
        data = lib.build_pair_data(*names, row['delay_days'], cache, index, files, bounds=bounds)
        ratio, shift = row['r_map_joint'], row['shift_map_joint']
        _, heights, _ = lib.conditional_profile(data, ratio, shift, H=41)
        summed = lib.to_summed(data)
        origins = np.array(data['peaks']) + [0., shift*data['dt']]
        output = f'aligned_distinct_{row["rank"]}.pdf'
        outputs = [output] if not main_only else []
        if row['rank'] <= 2:
            outputs.append('main_' + output)
        bg = lib.backgrounds(summed)[0]
        for filename in outputs:
            scores = (node_scores(summed,bg,shift,ratio,lib.x_grid(41),lib.SMOOTH)
                      if filename.startswith('main_') else None)
            annotation = None
            if scores is not None:
                followup = pd.read_csv(HERE.parent/f'distinct_{row["rank"]}_catalogue_followup.csv').iloc[0]
                candidate = ' / '.join(name.removeprefix('GRB') for name in names)
                annotation = pooled_annotation(candidate, followup.joint_B)
            plot_aligned(summed, bg, heights, shift, ratio, origins,
                         ['Earlier burst', 'Later burst, scaled'],
                         ' / '.join(names), '10–300', filename, scores=scores, annotation=annotation)
        print(names, len(heights), flush=True)


def pooled_annotation(candidate, bayes_factor):
    counts = pd.read_csv(HERE.parent / 'pooled_donor_fractions.csv')
    row = counts[(counts.candidate == candidate) & (counts.method == 'joint')].iloc[0]
    return bayes_factor, int(row.false_alarms), int(row.donors)


def trigger_episodes(main_only=False):
    events = ['GRB210812A', 'GRB081126A', 'GRB081122A',
              'GRB200716C', 'GRB110517B', 'GRB090717A']
    windows = json.loads((EPISODES/'results'/'windows.json').read_text())
    for event in events:
        if main_only and event != 'GRB210812A':
            continue
        row = pd.read_csv(EPISODES/'results'/f'{event}_fit.csv').set_index('method').loc['joint']
        raw, data, bg, shift, heights = best_fit(event, row)
        start = f.EVENTS[event]['start'] + raw['bounds'][0]/1000
        window = windows[event]
        np.testing.assert_allclose([start, data['window'], 1000*data['dt']],
                                  [window['start'], window['width'], window['dt_ms']], atol=1e-9)
        output = f'aligned_{event.lower()}.pdf'
        outputs = [output] if not main_only else []
        if event == 'GRB210812A':
            outputs.append('main_' + output)
        for filename in outputs:
            scores = (node_scores(data,bg,shift,row.ratio,f.x_grid(f.H),f.SMOOTH)
                      if filename.startswith('main_') else None)
            annotation = None
            if scores is not None:
                annotation = pooled_annotation(event, np.exp(row.lnB_LC))
            plot_aligned(data, bg, heights, shift, row.ratio, [0., row.delay],
                         ['Episode 1', 'Episode 2, scaled'], event, '12–294', filename,
                         scores=scores, annotation=annotation)
        print(event, len(heights), flush=True)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main-only', action='store_true', help='Redraw the three main-text fits.')
    args = parser.parse_args()
    distinct_pairs(args.main_only)
    trigger_episodes(args.main_only)
