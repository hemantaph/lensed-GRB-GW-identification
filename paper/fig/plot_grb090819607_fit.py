"""Reproduce the refined joint fit for the highest-ranked distinct-trigger pair."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
analysis = here.parents[1] / 'short_grb_node_analysis'
sys.path.insert(0, str(analysis))
import short_grb_lib as lib

saved = json.loads((analysis / 'top1_GRB090819607_GRB090924625_summary.json').read_text())
all_df = pd.read_csv(analysis / 'all_candidates_joint_results.csv', float_precision='round_trip')
row = all_df[(all_df.earlier_grb == saved['earlier_grb']) & (all_df.later_grb == saved['later_grb'])].iloc[0]

names = [saved['earlier_grb'], saved['later_grb']]
_, index, files = lib.load_bank_metadata()
bounds = (int(row.left_ms), int(row.right_ms), int(saved["dt_ms"]))
data = lib.build_pair_data(*names, saved['delay_days'], {}, index, files,
                           bounds=bounds)
fit = lib.evaluate_joint(data, lib.load_population(), H=41, R=35,
                         bg_draws=2048, col_draws=512, seed=967)
for key in ['lnB_morph', 'lnB_col', 'lnB_joint']:
    np.testing.assert_allclose(fit[key], saved[key], atol=1e-8, rtol=0)

z = fit['z']
grid, dt = data['grid'], data['dt']
r, shift = z['r_map'], int(z['shift_map'])
n, heights, node_times_ctr = lib.conditional_profile(data, r, shift, H=41)
print(f'dt={dt*1000:.0f} ms, bounds={bounds} ms, window={data["window"]:.3f} s, '
      f'nodes={n}, r={r:.4f}, shift={shift*dt*1000:+.0f} ms, B_LC={np.exp(fit["lnB_joint"]):.3f}')

centre_off = 0.5 * (data['left'] + data['right'])
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.25), sharex=True, layout='constrained')
for k, ax in enumerate(axes):
    on = z['d']['on'][k]
    rate = on['N'][0] / on['E'] - z['bg'][0][k]
    t_peak = on['t'] - data['peaks'][k]
    offset = [0, shift][k] * dt
    t_nodes = node_times_ctr + centre_off + offset
    profile = np.r_[0.0, heights, 0.0] * [1.0, r][k]
    ax.axhline(0, color='0.65', lw=0.5, ls=':')
    for b in (data['left'] + offset, data['right'] + offset):
        ax.axvline(b, color='#214961', ls='--', lw=0.8, alpha=0.8)
    ax.step(t_peak, rate, where='mid', lw=0.75, color='#536e90', label='GBM data')
    ax.plot(t_nodes, profile, lw=1.6, color='#c34212', label='Shared fit')
    ax.set_xlim(t_peak[0] - dt/2, t_peak[-1] + dt/2)
    ax.set_title(names[k].replace('GRB', 'GRB '), fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=8)
axes[0].legend(frameon=False, fontsize=8, loc='upper right', handlelength=1.35)
axes[0].set_ylabel(r'Net rate (counts s$^{-1}$ det$^{-1}$)', fontsize=9)
fig.supxlabel('Time from each reference peak (s)', fontsize=9)
out = here / 'grb090819607_fit.pdf'
fig.savefig(out)
print('Saved', out)
