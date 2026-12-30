"""Reconstruct the shared broadband spline at the saved delay and ratio."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]/'node_based_bayes_factor'/'six_candidates'))
import fitting as f

event = 'GRB210812A'
fit = pd.read_csv(f.HERE/'results'/f'{event}_fit.csv').set_index('method').loc['joint']
data = f.make_data(event, f.load_raw(event), f.summed(f.groups))
bg = f.backgrounds(data)[0]
shift = round((fit.delay-data['delay0'])/data['dt'])
assert np.isclose(data['delay0']+shift*data['dt'],fit.delay)
x = f.x_grid(f.H)
best = -np.inf
for n in f.NODES:
    prior = f.markov_prior(n,x)
    edges = []
    for i,on in enumerate(data['on']):
        edges.append(f.segment_loglik(on['N'][0],on['E'],bg[i],n,x*x,
                                      [1.,fit.ratio][i],[0,shift][i]))
    shared = f.join(*edges)
    score = f.forward(shared,prior)
    if score > best:
        best = score
        heights = f.modal_heights(shared,prior,x*x)

print('Nodes:',len(heights),'delay:',fit.delay,'ratio:',fit.ratio)
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.linewidth':.7})
fig, axes = plt.subplots(2,1,figsize=(6.2,3.65),sharex=True,layout='constrained')
for i,(ax,on) in enumerate(zip(axes,data['on'])):
    t = on['t'] - i*fit.delay
    counts = on['N'][0]
    rate = counts/on['E']-bg[i]
    model = [1.,fit.ratio][i]*f.spline(heights,i*shift)
    ax.axhline(0,color='0.73',lw=.6)
    ax.step(t,rate,where='mid',lw=.75,color='#56677b',label='GBM data')
    ax.plot(t,model,color='#be481f',lw=1.7,label='Shared fit')
    ax.text(.98,.75,f'Episode {i+1}',ha='right',transform=ax.transAxes,fontweight='bold')
    ax.set_xlim(-4,11)
    ax.tick_params(direction='in')
axes[0].legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.61,1.03),
               handlelength=1.8,columnspacing=1.3,fontsize=9)
axes[1].set_xlabel('Time relative to trigger after alignment (s)')
fig.supylabel(r'Net count rate (s$^{-1}$ detector$^{-1}$)',fontsize=10)
fig.savefig(here/'grb210812a_fit.pdf')
