"""Generate Figure 1: Joint (Delta t, R) distributions and marginal CDFs for
simulated lensed and unlensed short-GRB pairs, overlaid with:
  1. The 61 distinct-trigger pairs satisfying the 90% delay, flux-ratio, and sky-overlap cuts,
  2. The two highest-OLU distinct-trigger (multi-trigger) candidates,
  3. The two highest-OLU single-trigger (within-trigger) candidates.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA_DIR = ROOT / "data"
LER_DIR = DATA_DIR / "ler_data"
sys.path.insert(0, str(DATA_DIR))
from plotting_template import set_plot_style

set_plot_style()


def empirical_cdf(data: np.ndarray, limits: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    data = np.sort(data)
    grid = np.unique(np.concatenate([data, limits]))
    cdf = np.searchsorted(data, grid, side="right") / len(data)
    return grid, cdf


def main() -> None:
    lensed = json.loads((LER_DIR / "n_lensed_param_detectable_powerlaw_60_600sigma.json").read_text())
    unlensed = json.loads((LER_DIR / "n_unlensed_param_detectable_powerlaw.json").read_text())

    # Lensed 2-detected-image pairs
    det_l = np.asarray(lensed["pdet_net"]) == 1
    two = det_l.sum(axis=1) == 2
    pmask = det_l[two]
    times_l = np.asarray(lensed["time_delays"], float)[two][pmask].reshape(-1, 2)
    mu_l = np.asarray(lensed["magnifications"], float)[two][pmask].reshape(-1, 2)
    order_l = np.argsort(times_l, axis=1)
    times_l = np.take_along_axis(times_l, order_l, axis=1)
    mu_l = np.take_along_axis(mu_l, order_l, axis=1)
    dt_lensed_days = (times_l[:, 1] - times_l[:, 0]) / 86400.0
    ratio_lensed = np.abs(mu_l[:, 1] / mu_l[:, 0])

    # Unlensed pairs (exact Cell 22 seed=42)
    det_u = np.asarray(unlensed["pdet_net"]) == 1
    t_u = np.asarray(unlensed["geocent_time"], float)[det_u]
    d_u = np.asarray(unlensed["luminosity_distance"], float)[det_u]
    ord_u = np.argsort(t_u)
    t_u, d_u = t_u[ord_u], d_u[ord_u]
    i_u, j_u = np.triu_indices(len(t_u), k=1)
    rng = np.random.default_rng(42)
    chosen = rng.choice(len(i_u), size=5000, replace=False)
    i_u, j_u = i_u[chosen], j_u[chosen]
    dt_unlensed_days = (t_u[j_u] - t_u[i_u]) / 86400.0
    ratio_unlensed = (d_u[i_u] / d_u[j_u]) ** 2

    fig = plt.figure(figsize=(6.8, 6.5))
    gs = fig.add_gridspec(2, 2, width_ratios=(4, 1), height_ratios=(1, 4), hspace=0.05, wspace=0.05)
    ax = fig.add_subplot(gs[1, 0])
    ax_top = fig.add_subplot(gs[0, 0], sharex=ax)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax)

    for panel in (ax, ax_top, ax_right):
        panel.set_facecolor("#F4F4F8")

    groups = [
        ("Lensed GRBs (2 detected images)", dt_lensed_days, ratio_lensed, "C0"),
        ("Unlensed GRB pairs", dt_unlensed_days, ratio_unlensed, "C1"),
    ]

    handles: list[object] = []
    percentile = 0.90
    xlim = (-5.8, 2.6)
    ylim = (-1.4, 1.4)

    for label, delay, ratio, color in groups:
        valid = np.isfinite(delay) & np.isfinite(ratio) & (delay > 0) & (ratio > 0)
        x = np.log10(delay[valid])
        y = np.log10(ratio[valid])

        sns.kdeplot(
            x=x, y=y, levels=[0.10, 0.40, 0.68, 0.95],
            bw_adjust=2, color=color, linewidths=1.5, ax=ax,
        )
        handles.append(Line2D([], [], color=color, lw=1.6, label=label))

        x90 = np.quantile(x, percentile, method="inverted_cdf")
        y90 = np.quantile(y, percentile, method="inverted_cdf")

        x_grid, x_cdf = empirical_cdf(x, xlim)
        ax_top.step(x_grid, x_cdf, where="post", color=color, linewidth=1.5)
        mask_x = x_grid <= x90
        ax_top.fill_between(x_grid[mask_x], 0, x_cdf[mask_x], step="post", color=color, alpha=0.25, linewidth=0)
        ax_top.axvline(x90, color=color, linestyle=":", linewidth=1.2)

        y_grid, y_cdf = empirical_cdf(y, ylim)
        ax_right.plot(np.repeat(y_cdf, 2)[:-1], np.repeat(y_grid, 2)[1:], color=color, linewidth=1.5)
        mask_y = y_grid <= y90
        ax_right.fill_betweenx(y_grid[mask_y], 0, y_cdf[mask_y], step="post", color=color, alpha=0.25, linewidth=0)
        ax_right.axhline(y90, color=color, linestyle=":", linewidth=1.2)

    ax_top.axhline(percentile, color="0.4", linestyle="--", linewidth=0.8, alpha=0.6)
    ax_right.axvline(percentile, color="0.4", linestyle="--", linewidth=0.8, alpha=0.6)

    markers = {
        "1 s": 1 / 86400,
        "1 min": 1 / 1440,
        "1 hr": 1 / 24,
        "1 day": 1,
        "1 week": 7,
        "1 month": 30,
        "1 year": 365.25,
    }
    for label, days in markers.items():
        pos = np.log10(days)
        for panel in (ax, ax_top):
            panel.axvline(pos, color="0.4", linestyle="--", alpha=0.4, linewidth=1)
        ax.annotate(
            label, xy=(pos, 1), xycoords=ax.get_xaxis_transform(),
            xytext=(-2, -4), textcoords="offset points",
            ha="right", va="top", rotation=90, fontsize=10,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75),
        )

    # --- Three scatter types ONLY ---
    # 1. All 61 screened pairs (dt < 90%, r < 90%, 90% sky overlap)
    sky61 = pd.read_csv(ROOT / "short_grb_node_analysis" / "all_candidates_joint_results.csv")
    top2_multi_names = {"GRB090819607 / GRB090924625", "GRB150901924 / GRB150923297"}
    other59 = sky61[~sky61["event"].isin(top2_multi_names)]

    sc_61 = ax.scatter(
        np.log10(other59["delay_days"]),
        np.log10(other59["r_map_joint"]),
        marker="o", s=16, color="0.35", alpha=0.55, edgecolors="none", zorder=5,
        label=r"Screened pairs: $\Delta t, r < 90\%$, sky overlap (61)",
    )

    # 2. Two best OLU from multi-trigger (distinct triggers)
    multi_dt = np.array([36.017668, 21.372821])
    multi_r = np.array([1.127, 1.692])
    sc_multi = ax.scatter(
        np.log10(multi_dt), np.log10(multi_r),
        marker="D", s=58, facecolor="#d62728", edgecolor="white", linewidth=0.9, zorder=7,
        label=r"Top 2 distinct-trigger $\mathcal{O}_{\rm U}^{\rm L}$",
    )

    # 3. Two best OLU from single-trigger (within-trigger)
    single_dt = np.array([33.292 / 86400.0, 0.400 / 86400.0])
    single_r = np.array([0.246, 0.701])
    sc_single = ax.scatter(
        np.log10(single_dt), np.log10(single_r),
        marker="*", s=145, facecolor="#2ca02c", edgecolor="white", linewidth=0.8, zorder=8,
        label=r"Top 2 single-trigger $\mathcal{O}_{\rm U}^{\rm L}$",
    )

    # Clean non-overlapping labels for the 4 highlighted candidates
    ax.annotate("GRB 950830", xy=(np.log10(single_dt[1]), np.log10(single_r[1])),
                xytext=(8, 12), textcoords="offset points", fontsize=8.5, color="#1a6e1a",
                fontweight="bold", arrowprops=dict(arrowstyle="-", color="#1a6e1a", lw=0.8),
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8), zorder=9)
    ax.annotate("GRB 210812A", xy=(np.log10(single_dt[0]), np.log10(single_r[0])),
                xytext=(12, 10), textcoords="offset points", fontsize=8.5, color="#1a6e1a",
                fontweight="bold", arrowprops=dict(arrowstyle="-", color="#1a6e1a", lw=0.8),
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8), zorder=9)
    ax.annotate("150901 / 150923", xy=(np.log10(multi_dt[1]), np.log10(multi_r[1])),
                xytext=(-78, 18), textcoords="offset points", fontsize=8.0, color="#a81818",
                fontweight="bold", arrowprops=dict(arrowstyle="-", color="#a81818", lw=0.8),
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8), zorder=9)
    ax.annotate("090819 / 090924", xy=(np.log10(multi_dt[0]), np.log10(multi_r[0])),
                xytext=(-92, -26), textcoords="offset points", fontsize=8.0, color="#a81818",
                fontweight="bold", arrowprops=dict(arrowstyle="-", color="#a81818", lw=0.8),
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8), zorder=9)

    handles.extend([sc_61, sc_multi, sc_single])

    ax_top.set_ylabel("CDF", fontsize=12)
    ax_right.set_xlabel("CDF", fontsize=12)
    ax_top.set_ylim(0, 1.05)
    ax_right.set_xlim(0, 1.05)
    ax_top.set_yticks([0, 0.5, 0.9])
    ax_right.set_xticks([0, 0.5, 0.9])
    ax_top.tick_params(labelbottom=False)
    ax_right.tick_params(labelleft=False)

    ax.set(
        xlabel=r"$\log_{10}(\Delta t_{ij}/{\rm day})$",
        ylabel=r"$\log_{10}(R_{j/i})$",
        xlim=xlim,
        ylim=ylim,
    )
    ax.legend(handles=handles, loc="lower left", fontsize=8.8,
              facecolor="white", edgecolor="none", framealpha=0.85)

    out_pdf = HERE / "lensed_unlensed_grb_time_delay_magnification_ratio.pdf"
    out_png = HERE / "lensed_unlensed_grb_time_delay_magnification_ratio.png"
    plt.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_pdf)


if __name__ == "__main__":
    main()
