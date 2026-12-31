"""Plot the verified distinct-trigger odds, ordered by full odds."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
d = pd.read_csv(here.parents[1]/'short_grb_node_analysis/joint_odds_verified.csv',float_precision='round_trip')
before = np.log10(d['OLU time-sky-light']/d['BLU light'])
after = np.log10(d['OLU time-sky-light'])
rank = np.arange(1,len(d)+1)
fig, axes = plt.subplots(1,2,figsize=(8,3.05),gridspec_kw={'width_ratios':[1.52,1]},layout='constrained')
for ax,n in zip(axes,[61,10]):
    ax.axhline(0,color='0.25',ls='--',lw=.8)
    ax.vlines(rank[:n],before[:n],after[:n],color='.73',linewidth=.85)
    ax.scatter(rank[:n],before[:n],s=18,facecolors='white',edgecolors='#bd5618',label='Sky and time',zorder=3)
    ax.scatter(rank[:n],after[:n],s=14,color='#145577',label='Sky, time and light curve',zorder=4)
    ax.set(xlim=(0,n+1),xlabel='Rank by full odds',xticks=[1,10,20,30,40,50,61] if n==61 else rank[:n])
    ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel(r'$\log_{10}\,\mathcal{O}^{\mathrm{L}}_{\mathrm{U}}$')
axes[0].legend(frameon=False,fontsize=9,loc='lower left')
axes[1].set_ylim(np.floor(min(before[:10].min(),after[:10].min()))-.2,.3)
fig.savefig(here/'joint_odds_distribution.pdf')
