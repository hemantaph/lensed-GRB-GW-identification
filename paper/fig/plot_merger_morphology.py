"""Draw the paper comparison from the five existing single-burst fits."""
import os
from pathlib import Path

import matplotlib.pyplot as plt
import nbformat
import numpy as np

from plot_aligned_light_curves import HERE, REPO, BLUE

# Run the data and fit cells of each plotting notebook in its own directory.
def fit_cells(folder, notebook, stop):
    old_dir = Path.cwd()
    notebook = nbformat.read(REPO/folder/notebook, as_version=4)
    namespace = {}
    try:
        os.chdir(REPO/folder)
        for cell in notebook.cells[:stop]:
            if cell.cell_type == 'code':
                exec(compile(cell.source, str(folder), 'exec'), namespace)
    finally:
        os.chdir(old_dir)
    return namespace


def rebin_for_display(data, factor):
    edges = data['edges'][::factor]
    exposure = data['E'].reshape(-1, factor)
    valid = (exposure > 0).all(axis=1)
    display = {'edges': edges}
    for key in ['net', 'model']:
        rate = data[key].reshape(-1, factor)
        mean = np.full(len(exposure), np.nan)
        mean[valid] = ((rate[valid]*exposure[valid]).sum(axis=1)
                       / exposure[valid].sum(axis=1))
        display[key] = mean
    return display


def main():
    nearby = fit_cells('GRB170817A', 'GRB170817A_light_curve.ipynb', 7)
    others = fit_cells('merger_GRB_morphology', 'morphology.ipynb', 7)
    curves = {'GRB 170817A': dict(edges=nearby['fit_edges'], net=nearby['rate'],
                                  model=nearby['model']), **others['curves']}
    fig, panels = plt.subplots(3, 2, figsize=(6.4, 4.55), layout='constrained')
    for ax, (name, data) in zip(panels.flat, curves.items()):
        # Show the broad structure of the long bursts in 512 ms bins.
        if name in ['GRB 211211A', 'GRB 230307A']:
            data = rebin_for_display(data, factor=4)
        edges = data['edges']
        ax.axhline(0, color='.65', lw=.5)
        ax.stairs(data['net'], edges, baseline=None, color=BLUE, lw=.7, label='GBM data')
        ax.plot((edges[:-1]+edges[1:])/2, data['model'], lw=1.0,
                color='#171717', label='Node fit')
        if name in others['bad_time']:
            missing = np.flatnonzero(~np.isfinite(data['net']))
            ax.axvspan(edges[missing[0]], edges[missing[-1]+1], color='.90', zorder=0)
        ax.set_title(name, loc='left', fontsize=9)
        ax.set_title(f'{1000*(edges[1]-edges[0]):g} ms', loc='right', fontsize=8)
        ax.set_xlim(edges[0], edges[-1])
        ax.tick_params(labelsize=8, direction='in')
    ax = panels.flat[-1]
    ax.axis('off')
    ax.legend(*panels.flat[0].get_legend_handles_labels(), loc='center', frameon=False)
    fig.supxlabel('Time since GBM trigger (s)')
    fig.supylabel('Net count rate (counts/s/detector)')
    fig.savefig(HERE/'merger_morphology.pdf')


if __name__ == '__main__':
    main()
