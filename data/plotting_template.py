"""Shared plotting style and KDE templates for the project notebooks."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde


def set_plot_style():
    """Apply the grey background, white grid, and LaTeX fonts to subsequent plots."""
    sns.set_theme(style="darkgrid", context="notebook", rc={
        "axes.facecolor": "#F4F4F8",
        "figure.facecolor": "white",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "white",
        "grid.linestyle": "-",
        "grid.linewidth": 1.0,
        "grid.alpha": 1.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "mathtext.fontset": "custom",
        "savefig.dpi": 150,
        "axes.labelsize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 16,
        "legend.title_fontsize": 16,
    })


@mpl.rc_context()
def plot_joint_kde(data, x, y, hue, *, palette=None, xlabel=None, ylabel=None,
                   xlim=None, ylim=None, levels=(0.10, 0.40, 0.68, 0.95),
                   bw_adjust=1.8, figsize=(6, 6), legend_fontsize=16,
                   label_fontsize=16, tick_fontsize=14, scatter_alpha=0.4,
                   kde_alpha=0.9, marginal_alpha=0.3, kde_linewidth=1.5,
                   marginal_linewidth=1, scatter_size=20):
    """Plot paired columns by group and return the Seaborn JointGrid.

    Supply a palette dictionary to set group colors and legend order.
    Levels use Seaborn's iso-proportion convention: 0.10 encloses about
    90% of the estimated probability mass. Axis limits only set the view.
    figsize sets the full figure size in inches. Font sizes and linewidths
    are in points, scatter_size is in points squared, and alpha ranges
    from 0 (transparent) to 1 (opaque).
    """
    set_plot_style()
    mpl.rcParams.update({
        "axes.labelsize": label_fontsize,
        "xtick.labelsize": tick_fontsize,
        "ytick.labelsize": tick_fontsize,
        "legend.fontsize": legend_fontsize,
        "legend.title_fontsize": legend_fontsize,
    })
    groups = data[hue].dropna().unique()
    if palette is None:
        palette = dict(zip(groups, sns.color_palette(n_colors=len(groups))))

    g = sns.jointplot(
        data=data, x=x, y=y, hue=hue, palette=palette, kind="scatter", height=figsize[1],
        joint_kws=dict(marker=".", alpha=scatter_alpha, s=scatter_size, legend=False),
        marginal_kws=dict(fill=True, alpha=marginal_alpha, linewidth=marginal_linewidth),
    )
    g.figure.set_size_inches(*figsize)

    handles = []
    for group, color in palette.items():
        if group in groups:
            sns.kdeplot(
                data=data[data[hue] == group], x=x, y=y, ax=g.ax_joint,
                levels=levels, bw_adjust=bw_adjust, color=color,
                linewidths=kde_linewidth, alpha=kde_alpha, fill=False,
            )
            handles.append(Line2D([], [], color=color, linewidth=kde_linewidth,
                                  alpha=kde_alpha, label=group))

    g.set_axis_labels(xlabel or x, ylabel or y)
    g.ax_joint.set(xlim=xlim, ylim=ylim)
    g.ax_joint.legend(handles=handles, title=hue, loc="upper right",
                      handlelength=2, frameon=True, facecolor="white",
                      edgecolor="none", framealpha=0.6)
    return g


@mpl.rc_context()
def plot_1d_kde(samples, *, xlabel=None, ylabel="Probability density",
                xlim=None, figsize=(6, 4), show_hist=False, bins=30,
                bw_method=None, legend_fontsize=16, label_fontsize=16,
                tick_fontsize=14, kde_alpha=1.0, hist_alpha=0.45,
                kde_linewidth=2):
    """Plot one Gaussian KDE per label in a dictionary of 1D sample arrays.

    Each KDE and optional step histogram is normalized independently.
    bw_method is passed to scipy.stats.gaussian_kde (default: Scott's rule).
    xlim sets the displayed range. All samples are used in each fit.
    figsize is in inches, font sizes and kde_linewidth are in points,
    and kde_alpha and hist_alpha range from 0 (transparent) to 1 (opaque).
    Returns the Matplotlib axes.
    """
    set_plot_style()
    fig, ax = plt.subplots(figsize=figsize)
    colors = sns.color_palette(n_colors=len(samples))
    for (label, values), color in zip(samples.items(), colors):
        values = np.asarray(values)
        kde = gaussian_kde(values, bw_method=bw_method)
        if xlim is None:
            bandwidth = np.sqrt(kde.covariance[0, 0])
            grid = np.linspace(values.min() - 3 * bandwidth,
                               values.max() + 3 * bandwidth, 512)
        else:
            grid = np.linspace(*xlim, 512)

        if show_hist:
            sns.histplot(x=values, bins=bins, stat="density", element="step",
                         fill=False, color=color, alpha=hist_alpha, ax=ax)
        ax.plot(grid, kde(grid), color=color, label=label,
                linewidth=kde_linewidth, alpha=kde_alpha)

    ax.set_xlim(xlim)
    ax.set_xlabel(xlabel, fontsize=label_fontsize)
    ax.set_ylabel(ylabel, fontsize=label_fontsize)
    ax.tick_params(axis="both", which="both", labelsize=tick_fontsize)
    ax.legend(fontsize=legend_fontsize, facecolor="white",
              edgecolor="none", framealpha=0.6)
    fig.tight_layout()
    return ax
