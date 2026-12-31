"""Plot the distribution of verified distinct-trigger posterior odds (OLU)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
d = pd.read_csv(here.parents[1] / 'short_grb_node_analysis/joint_odds_verified.csv',
                float_precision='round_trip')
before = np.log10(d['OLU time-sky-light'] / d['BLU light'])
after = np.log10(d['OLU time-sky-light'])

plt.rcParams.update({
    'font.size': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3), layout='constrained')

# (a) Full range
ax = axes[0]
bins_full = np.arange(2*np.floor(min(before.min(),after.min())/2)-2, 2, 2)
ax.hist(before, bins=bins_full, histtype='step', lw=1.8, color='#145577',
        label='Sky + time')
ax.hist(after, bins=bins_full, histtype='step', lw=1.8, ls='--', color='#cc571d',
        label='Sky + time + light curve')
ax.axvline(0, color='0.35', ls=':', lw=1.0)
ax.set_xlim(bins_full[0], 1.5)
ax.set_xlabel(r'$\log_{10}\,\mathcal{O}^{\mathrm{L}}_{\mathrm{U}}$')
ax.set_ylabel('Number of pairs')
ax.set_title('(a) Full range')
ax.legend(frameon=False, fontsize=9, loc='upper left')

# (b) Zoomed range
ax = axes[1]
bins_zoom = np.arange(-8.0, 0.25, 0.25)
ax.hist(before, bins=bins_zoom, histtype='step', lw=1.8, color='#145577',
        label='Sky + time')
ax.hist(after, bins=bins_zoom, histtype='step', lw=1.8, ls='--', color='#cc571d',
        label='Sky + time + light curve')
ax.axvline(0, color='0.35', ls=':', lw=1.0)
ax.set_xlim(-8.0, 0.3)
ax.set_xlabel(r'$\log_{10}\,\mathcal{O}^{\mathrm{L}}_{\mathrm{U}}$')
ax.set_ylabel('Number of pairs')
ax.set_title('(b) Zoomed range')

out = here / 'joint_olu_distribution.pdf'
fig.savefig(out)
print('Saved', out)
