"""Figures included in the manuscript. Run from the package root."""

from pathlib import Path
import numpy as np, csv
from astropy.io import fits
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.special import logsumexp
from analysis import ROOT, NODES, background, prior, modal_path, evidence_edges
from population import grids, load_case

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 9,
        "mathtext.fontset": "cm",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#4b5458",
        "axes.linewidth": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "pdf.fonttype": 42,
        "axes.labelpad": 3,
    }
)
blue = "#115b92"
red = "#b94b23"
grey = "#727c82"
teal = "#037460"
dest = ROOT / "figs"
dest.mkdir(exist_ok=True)


def done(fig, name):
    fig.savefig(dest / (name + ".pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def windows():
    # Panels show only the counts used in the fit. Gaps between the shaded regions are unused.
    d = np.load(ROOT / "wide_data" / "081126A.npz")
    fig, ax = plt.subplots(figsize=(6.35, 2.18))
    for i, col in enumerate([blue, red]):
        on = d["on" + str(i)]
        off = d["off" + str(i)]
        fit = background(on, off, 0)[0]
        t = on[:, 0]
        a, b = t[0] - d["dt"] / 2, t[-1] + d["dt"] / 2
        for v in np.split(off, np.where(np.diff(off[:, 0]) > 0.3)[0] + 1):
            h = (v[1, 0] - v[0, 0]) / 2
            ax.axvspan(v[0, 0] - h, v[-1, 0] + h, color=col, alpha=0.095, lw=0)
            ax.step(v[:, 0], v[:, 2] / v[:, 1], where="mid", color=col, lw=0.65)
        ax.axvspan(a, b, color="0.7", alpha=0.18, lw=0)
        ax.step(t, on[:, 2] / on[:, 1], where="mid", color="#222831", lw=0.7)
        ax.plot(t, fit, color=col, lw=1.8)
        ax.text(
            (a + b) / 2,
            ax.get_ylim()[1] * 1.04,
            "Episode " + str(i + 1),
            ha="center",
            fontsize=8.5,
        )
    ax.set_ylabel("Counts per second\nper detector")
    ax.set_xlabel("Time from the GBM trigger (s)")
    ax.set_xlim(-26, 87)
    ax.set_ylim(285, 890)
    ax.legend(
        handles=[
            Patch(facecolor=blue, alpha=0.45, label="Background for episode 1"),
            Patch(facecolor=red, alpha=0.45, label="Background for episode 2"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        ncol=2,
        fontsize=8.4,
    )
    done(fig, "windows")


def spline():
    d = np.load(ROOT / "data/sim_copy.npz")
    on = d["on0"]
    off = d["off0"]
    b = background(on, off, 0)[0]
    u = on[:, 0]
    W = 192 * float(d["dt"])
    x = np.arange(73)
    h = x * x
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.25), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    for n, ax in zip([8, 32], axes):
        ids = modal_path(evidence_edges(on, b, 0, n, h, 1, np.array([0])), prior(n, x))
        edges = np.linspace(0, W, n + 1)
        centers = (edges[:-1] + edges[1:]) / 2
        ax.step(u, on[:, 2] / on[:, 1] - b, where="mid", color="#9ba5aa", lw=0.66)
        ax.axhline(0, lw=0.65, color="0.35")
        ax.vlines(edges, 0, 445, lw=0.45, colors="#d5dce1", zorder=0)
        ax.plot(np.r_[0, centers, W], np.r_[0, h[ids], 0], lw=1.55, c=blue)
        ax.scatter(
            centers,
            h[ids],
            s=11,
            facecolor=blue,
            edgecolor="white",
            linewidths=0.35,
            zorder=3,
        )
        ax.set(xlabel="Time (s)", xlim=(0, W), ylim=(-158, 490))
        ax.text(
            0.95, 0.90, rf"$n={n}$", ha="right", transform=ax.transAxes, fontsize=11
        )
    axes[0].set_ylabel("Net rate per detector (s$^{-1}$)")
    done(fig, "nodes")


def noise():
    d, z, inf = load_case("sim_copy", ROOT / "widefine")
    r = inf["r"]
    lag = int(round((inf["delay"] - float(d["delay"])) / float(d["dt"])))
    idx = np.arange(12, 204)
    ix = [idx, idx + lag]
    t = d["on0"][idx, 0]
    e = np.stack([d[f"on{i}"][ix[i], 1] for i in [0, 1]])
    b = np.stack([z["back"][0, i, ix[i]] for i in [0, 1]])
    f = z["fits"][0, 0, 0, idx]
    mu = e * (b + np.array([f, r * f]))
    rng = np.random.default_rng(415)
    fig, axes = plt.subplots(2, 1, figsize=(6.35, 2.98), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.16)
    for ax, q in zip(axes, [1.0, 0.1]):
        draws = rng.poisson(mu * q, (5000, 2, len(t)))
        y = (draws / (e * q) - b) * np.array([r, 1])[:, None]
        lo, hi = np.quantile(y[:, 1], [0.025, 0.975], axis=0)
        ax.fill_between(t, lo, hi, step="mid", color="#e0e6e8")
        for i, c in enumerate([blue, red]):
            ax.step(
                t,
                y[0, i],
                where="mid",
                c=c,
                lw=0.75,
                label=["Episode 1 scaled by $r$", "Episode 2 shifted by $-\\Delta t$"][
                    i
                ],
            )
        ax.plot(t, r * f, c="k", lw=1.4, label="Common mean")
        ax.text(
            0.98,
            0.79,
            f"{(r*f*e[1]*q).sum():,.0f} expected source counts",
            transform=ax.transAxes,
            ha="right",
            fontsize=8,
            bbox={"color": "white", "pad": 0.6},
        )
        ax.set_xlim(0, 6.15)
    axes[0].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    fig.text(0.013, 0.5, "Net rate per detector (s$^{-1}$)", rotation=90, va="center")
    axes[-1].set_xlabel("Aligned time (s)")
    done(fig, "noise")


def real():
    fig, ax = plt.subplots(2, 2, figsize=(6.42, 3.25), sharex="col")
    fig.subplots_adjust(wspace=0.24, hspace=0.08)
    for j, k in enumerate(["081126A", "210812A"]):
        d, z, inf = load_case(k, ROOT / "widefine")
        r = inf["r"]
        lag = round((inf["delay"] - float(d["delay"])) / float(d["dt"]))
        ix = np.arange(12, 204)
        for i in (0, 1):
            a = ax[i, j]
            idx = ix + i * lag
            on = d["on" + str(i)]
            t = d["on0"][ix, 0]
            y = on[idx, 2] - z["back"][0, i, idx] * on[idx, 1]
            a.step(t, y, c="#8a9499", where="mid", lw=0.64)
            a.axhline(0, lw=0.5, c="0.4")
            a.plot(t, z["fits"][1, 0, i, idx] * on[idx, 1], color=red, lw=1.35, ls="--")
            a.plot(t, z["fits"][0, 0, i, idx] * on[idx, 1], color=blue, lw=1.45)
            a.set_xlim(t[0], t[-1])
            if i == 0:
                a.set_title("GRB " + k, fontsize=10)
            else:
                a.set_xlabel("Aligned time (s)")
            if j == 0:
                a.set_ylabel(f"Episode {i+1}\nnet counts")
    done(fig, "fits")


def evidence():
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.22))
    fig.subplots_adjust(wspace=0.33)
    for k, col in zip(["081126A", "210812A"], [red, blue]):
        d, z, inf = load_case(k, ROOT / "widefine")
        w = np.ones(len(z["sh"]))
        w[[0, -1]] = 0.5
        v = np.ones(len(z["rs"]))
        v[[0, -1]] = 0.5
        a, b = z["znL"]
        l = logsumexp(a + logsumexp(b, axis=0) + np.log(v[:, None] * w), axis=(1, 2))
        ax[0].plot(range(len(l)), l - l.max(), "o-", color=col, ms=3.2, lw=1.1, label=k)
        lag = z["sh"] * d["dt"]
        ax[1].plot(lag, z["post"].sum(0), "o-", color=col, ms=3.1, lw=1.15)
    ax[0].set_xticks(range(len(NODES)), NODES)
    ax[0].set_xlabel("Soft-band node count $n$")
    ax[0].set_ylabel("Relative log evidence")
    ax[0].legend(frameon=False, fontsize=8, loc="best")
    ax[1].set_xlabel(r"$\Delta t-\Delta t_0$ (s)")
    ax[1].set_ylabel("Probability per delay bin")
    done(fig, "evidence")


if __name__ == "__main__":
    windows()
    spline()
    noise()
    real()
    evidence()
