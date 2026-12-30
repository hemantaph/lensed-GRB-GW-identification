"""Reproduce the refined joint fit and plot its conditional shared profile."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
analysis = here.parents[1] / 'short_grb_node_analysis'
sys.path.insert(0, str(analysis))
import short_grb_lib as lib

saved = json.loads((analysis / 'top1_GRB220730659_GRB220820998_summary.json').read_text())
names = [saved['earlier_grb'], saved['later_grb']]
_, index, files = lib.load_bank_metadata()
data = lib.build_pair_data(*names, saved['delay_days'], {}, index, files)
fit = lib.evaluate_joint(data, lib.load_population(), H=41, R=35,
                         bg_draws=2048, col_draws=512, seed=967)
for key in ['lnB_morph', 'lnB_col', 'lnB_joint']:
    np.testing.assert_allclose(fit[key], saved[key], atol=1e-8, rtol=0)

# Select the alignment and scale from the summed-count posterior, then
# choose the node count by marginal likelihood and the heights by joint mode.
z = fit['z']
r, shift = z['r_map'], z['shift_map']
i = np.argmin(abs(z['y']-np.log(r)))
j = list(lib.SHIFTS).index(shift)
scores = z['bands'][0]['ZL'][:, i, j]
n = lib.NODES[np.argmax(scores)]
x = lib.x_grid(z['H'])
prior = lib.markov_prior(n, x)
edges = []
for k, on in enumerate(z['d']['on']):
    edges.append(lib.segment_loglik(on['N'][0], on['E'], z['bg'][0][k], n,
                                    x*x, [1,r][k], [0,shift][k]))
joint = lib.join(*edges)
np.testing.assert_allclose(lib.forward(joint, prior), max(scores))
heights = lib.modal_heights(joint, prior, x*x)
dt = data['dt']
print('bin width (s), nodes, ratio, shift (s), B_LC', dt, n, r, shift*dt, np.exp(fit['lnB_joint']))

fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.12), sharex=True, layout='constrained')
for k, ax in enumerate(axes):
    on = z['d']['on'][k]
    rate = on['N'][0]/on['E'] - z['bg'][0][k]
    t = (np.arange(len(rate))+0.5-108)*dt
    profile = [1,r][k]*lib.spline(heights, [0,shift][k])
    ax.axhline(0, color='0.65', lw=.5, ls=':')
    ax.step(t, rate, where='mid', lw=.75, color='#536e90', label='GBM data')
    ax.plot(t, profile, lw=1.6, color='#c34212', label='Shared fit')
    ax.set(xlim=(-108*dt,108*dt),xticks=[-.4,-.2,0,.2,.4])
    ax.set_title(names[k].replace('GRB','GRB '), fontsize=10)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(labelsize=8)
axes[0].legend(frameon=False, fontsize=8, loc='upper left', handlelength=1.35)
axes[0].set_ylabel(r'Net rate (counts s$^{-1}$ det$^{-1}$)',fontsize=9)
fig.supxlabel('Time from each window centre (s)', fontsize=9)
fig.savefig(here/'grb220730659_fit.pdf')
