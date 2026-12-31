"""
Generate publication-quality diagnostic plots for the pilot galaxy-lens &
host-galaxy association search.

Outputs (PNG + PDF) in galaxy_lens_search/:
  1. fig1_sky_overlap_lenses.{png,pdf}
     3-panel tangent-plane sky maps for the 3 pilot GRB pairs showing
     GRB 1 & GRB 2 90% CR contours, joint sky posterior heatmap, and
     lenscat matches (probable vs confident, highlighting top candidates).
  2. fig2_ler_kde_priors_and_bf.{png,pdf}
     4-panel figure of ler conditional KDE priors vs background and
     resulting Bayes factor curves for zl, sigma, theta_E, and host zs.
  3. fig3_candidate_ranking_and_catalog_bf.{png,pdf}
     Top candidate association Bayes factors per pair, catalog-marginalized
     B_lens^cat(f_cat), and Fermi-GBM vs arcsecond follow-up localization power.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import healpy as hp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lens_association_lib import (
    FULL_SKY_DEG2,
    LerLensPriorKDE,
    compute_pair_sky_products,
    field_vdf_pdf,
    load_gbm_healpix_map,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
LER_DIR = REPO_ROOT / "data" / "ler_data"
NODE_DIR = REPO_ROOT / "short_grb_node_analysis"
SKY_MAP_DIR = Path(
    os.environ.get(
        "GRB_SKY_MAP_DIR",
        "/Volumes/hemantaphurailatpam@gmail.com/phd/mypackages/GRB/data/sky_maps",
    )
)

PILOT_PAIRS = [
    ("GRB090819607_GRB090924625", "GRB090819607", "GRB090924625",
     "glg_healpix_all_bn090819607_v00.fit", "glg_healpix_all_bn090924625_v00.fit",
     NODE_DIR / "top1_GRB090819607_GRB090924625_summary.json"),
    ("GRB231012231_GRB231024556", "GRB231012231", "GRB231024556",
     "glg_healpix_all_bn231012231_v00.fit", "glg_healpix_all_bn231024556_v00.fit",
     NODE_DIR / "top2_GRB231012231_GRB231024556_summary.json"),
    ("GRB150901924_GRB150923297", "GRB150901924", "GRB150923297",
     "glg_healpix_all_bn150901924_v00.fit", "glg_healpix_all_bn150923297_v00.fit",
     NODE_DIR / "top3_GRB150901924_GRB150923297_summary.json"),
]

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
})


def wrap_ra_near(ra_deg: np.ndarray, center_ra: float) -> np.ndarray:
    """Shift RA values continuously around center_ra in degrees."""
    return center_ra + ((ra_deg - center_ra + 180.0) % 360.0 - 180.0)


def plot_fig1_sky_maps() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)

    for ax, (pid, g1, g2, f1, f2, sjson) in zip(axes, PILOT_PAIRS):
        prev = json.loads(sjson.read_text())
        dt_days = float(prev["delay_days"])
        map1 = load_gbm_healpix_map(SKY_MAP_DIR / f1)
        map2 = load_gbm_healpix_map(SKY_MAP_DIR / f2)
        pair_sky = compute_pair_sky_products(map1, map2)
        nside = int(pair_sky["nside"])

        # Center around peak of joint sky posterior
        peak_pix = int(np.argmax(pair_sky["p_joint"]))
        th_c, ph_c = hp.pix2ang(nside, peak_pix, nest=True)
        ra_c = float(np.rad2deg(ph_c))
        dec_c = float(90.0 - np.rad2deg(th_c))

        # Determine angular extent from joint 90% CR & overlap 90% CR
        j_pix = np.where(pair_sky["reg90_joint"] | pair_sky["overlap90"])[0]
        th_j, ph_j = hp.pix2ang(nside, j_pix, nest=True)
        ra_j = wrap_ra_near(np.rad2deg(ph_j), ra_c)
        dec_j = 90.0 - np.rad2deg(th_j)
        span_dec = max(14.0, 0.65 * (dec_j.max() - dec_j.min()) + 5.0)
        cos_dec = max(np.cos(np.deg2rad(dec_c)), 0.25)
        span_ra = max(span_dec / cos_dec, 0.65 * (ra_j.max() - ra_j.min()) + 6.0)
        span_ra = min(span_ra, 65.0)
        span_dec = min(span_dec, 40.0)

        ra_grid = np.linspace(ra_c - span_ra, ra_c + span_ra, 220)
        dec_grid = np.linspace(max(-89.0, dec_c - span_dec), min(89.0, dec_c + span_dec), 220)
        RA, DEC = np.meshgrid(ra_grid, dec_grid)
        pix_grid = hp.ang2pix(
            nside, np.deg2rad(90.0 - DEC), np.deg2rad(RA % 360.0), nest=True
        )

        # Background: log10(B_sky|L)
        dens_j = pair_sky["density_joint"][pix_grid]
        img = np.log10(np.maximum(dens_j, 1e-3))
        im = ax.pcolormesh(
            RA, DEC, img, shading="auto", cmap="Greys", vmin=-0.5, vmax=np.log10(max(dens_j.max(), 10.0)), alpha=0.75
        )
        cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.85)
        cbar.set_label(r"$\log_{10} B_{\mathrm{sky}\mid L}(\Omega)$")

        # 90% CR contours
        ax.contour(RA, DEC, map1["searched_prob"][pix_grid], levels=[0.90], colors="#1f77b4", linewidths=1.5, linestyles="-")
        ax.contour(RA, DEC, map2["searched_prob"][pix_grid], levels=[0.90], colors="#ff7f0e", linewidths=1.5, linestyles="--")
        ax.contour(RA, DEC, pair_sky["searched_prob_joint"][pix_grid], levels=[0.90], colors="#2ca02c", linewidths=1.2, linestyles=":")

        # Proxy legend entries for contours
        ax.plot([], [], color="#1f77b4", lw=1.5, ls="-", label=f"{g1} 90%")
        ax.plot([], [], color="#ff7f0e", lw=1.5, ls="--", label=f"{g2} 90%")
        ax.plot([], [], color="#2ca02c", lw=1.2, ls=":", label="Joint 90% CR")

        # Overlay lenscat matches in overlap90
        df_ov = pd.read_csv(OUT_DIR / f"lenses_overlap90_{pid}.csv")
        if len(df_ov) > 0:
            ra_l = wrap_ra_near(df_ov["RA_deg"].to_numpy(), ra_c)
            dec_l = df_ov["DEC_deg"].to_numpy()
            is_conf = (df_ov["grading"] == "confident").to_numpy()
            is_clu = (df_ov["type"] == "cluster").to_numpy()
            is_gal_prob = (~is_conf) & (~is_clu)
            is_gal_conf = is_conf & (~is_clu)

            if is_gal_prob.any():
                ax.scatter(ra_l[is_gal_prob], dec_l[is_gal_prob], s=14, c="#5b8fd9", alpha=0.55,
                           edgecolors="none", label=f"Probable gal ({is_gal_prob.sum()})", zorder=3)
            if is_gal_conf.any():
                ax.scatter(ra_l[is_gal_conf], dec_l[is_gal_conf], s=32, c="#d62728", marker="^",
                           edgecolors="k", linewidths=0.4, label=f"Confident gal ({is_gal_conf.sum()})", zorder=4)
            if is_clu.any():
                ax.scatter(ra_l[is_clu], dec_l[is_clu], s=28, c="#9467bd", marker="s", alpha=0.75,
                           edgecolors="k", linewidths=0.3, label=f"Cluster ({is_clu.sum()})", zorder=4)

            # Highlight top galaxy candidate
            gal_ov = df_ov[df_ov["type"] == "galaxy"]
            if len(gal_ov) > 0:
                top = gal_ov.iloc[0]
                ra_top = float(wrap_ra_near(np.array([top["RA_deg"]]), ra_c)[0])
                ax.scatter([ra_top], [top["DEC_deg"]], s=140, facecolors="none",
                           edgecolors="#ffd700", linewidths=2.0, zorder=5,
                           label=f"Top gal: {top['name']}")

        ax.invert_xaxis()
        ax.set_xlabel("RA (deg)")
        ax.set_ylabel("Dec (deg)")
        ax.set_title(
            f"{g1} / {g2}\n"
            f"$\\Delta t={dt_days:.1f}$ d, $A_{{\\rm ov90}}={pair_sky['overlap90_deg2']:.1f}\\,\\mathrm{{deg}}^2$, "
            f"$N_{{\\rm lens}}={len(df_ov)}$"
        )
        ax.legend(loc="best", frameon=True, framealpha=0.85, fontsize=7.5)

    fig.savefig(OUT_DIR / "fig1_sky_overlap_lenses.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig1_sky_overlap_lenses.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_kde_priors() -> None:
    kde = LerLensPriorKDE(
        lensed_json=LER_DIR / "n_lensed_param_detectable_powerlaw_60_600sigma.json",
        unlensed_json=LER_DIR / "n_unlensed_param_detectable_powerlaw.json",
    )
    pair_dts = [
        ("GRB090819607/090924625 (36.0 d)", 36.0177, "#1f77b4"),
        ("GRB231012231/231024556 (12.3 d)", 12.3252, "#ff7f0e"),
        ("GRB150901924/150923297 (21.4 d)", 21.3728, "#2ca02c"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), constrained_layout=True)

    # Panel (a): Lens redshift zl
    ax = axes[0, 0]
    z_grid = np.linspace(0.03, 2.2, 400)
    ax.plot(z_grid, kde.pdf_zl_lenscat_bg(z_grid), "k--", lw=1.8, label=r"`lenscat` galaxy bg $p_{\rm cat}(z_l)$")
    ax.plot(z_grid, kde.pdf_zl_lensed(z_grid), color="0.45", lw=1.5, ls=":", label=r"`ler` marginal $p_{\rm ler}(z_l\mid H_L)$")
    for lbl, dt, col in pair_dts:
        ax.plot(z_grid, kde.pdf_zl_lensed(z_grid, dt_days=dt), color=col, lw=1.6, label=lbl)
    ax.set_xlabel(r"Lens redshift $z_l$")
    ax.set_ylabel("Probability density")
    ax.set_title("(a) Lens Redshift Prior: `ler` Conditional KDE vs `lenscat`")
    ax.legend(frameon=False, fontsize=8)
    ax_r = ax.twinx()
    ax_r.plot(z_grid, kde.B_zl(z_grid, dt_days=36.0177), color="#d62728", lw=1.2, alpha=0.6, ls="-.")
    ax_r.set_ylabel(r"$B_{z_l}$ (at $\Delta t=36$ d)", color="#d62728")
    ax_r.tick_params(axis="y", labelcolor="#d62728")
    ax_r.set_yscale("log")
    ax_r.set_ylim(0.1, 100)

    # Panel (b): Velocity dispersion sigma
    ax = axes[0, 1]
    s_grid = np.linspace(65.0, 420.0, 400)
    ax.plot(s_grid, field_vdf_pdf(s_grid), "k--", lw=1.8, label=r"Field ETG VDF $p_{\rm bg}^{\rm field}(\sigma)$")
    ax.plot(s_grid, kde.pdf_sigma_lensed(s_grid), color="0.45", lw=1.5, ls=":", label=r"`ler` marginal $p_{\rm ler}(\sigma\mid H_L)$")
    for lbl, dt, col in pair_dts:
        ax.plot(s_grid, kde.pdf_sigma_lensed(s_grid, dt_days=dt), color=col, lw=1.6, label=lbl)
    ax.set_xlabel(r"Lens velocity dispersion $\sigma$ (km s$^{-1}$)")
    ax.set_ylabel("Probability density")
    ax.set_title(r"(b) Velocity Dispersion Prior: Strong $\Delta t$ Conditioning")
    ax.legend(frameon=False, fontsize=8)
    ax_r = ax.twinx()
    ax_r.plot(s_grid, kde.B_sigma_vs_field(s_grid, dt_days=36.0177), color="#d62728", lw=1.2, alpha=0.6, ls="-.")
    ax_r.set_ylabel(r"$B_\sigma^{\rm field}$ (at $\Delta t=36$ d)", color="#d62728")
    ax_r.tick_params(axis="y", labelcolor="#d62728")
    ax_r.set_yscale("log")
    ax_r.set_ylim(0.1, 500)

    # Panel (c): Einstein radius theta_E
    ax = axes[1, 0]
    t_grid = np.linspace(0.05, 2.5, 400)
    ax.plot(t_grid, kde.pdf_thetaE_lensed(t_grid), color="0.45", lw=1.5, ls=":", label=r"`ler` marginal $p_{\rm ler}(\theta_E\mid H_L)$")
    for lbl, dt, col in pair_dts:
        ax.plot(t_grid, kde.pdf_thetaE_lensed(t_grid, dt_days=dt), color=col, lw=1.6, label=lbl)
    ax.set_xlabel(r"SIS Einstein radius $\theta_E$ (arcsec)")
    ax.set_ylabel("Probability density")
    ax.set_title(r"(c) Lens Einstein Radius Prior Conditioned on $\Delta t$")
    ax.legend(frameon=False, fontsize=8)
    ax_r = ax.twinx()
    ax_r.plot(t_grid, kde.B_thetaE_vs_lenscat(t_grid, dt_days=36.0177), color="#d62728", lw=1.2, alpha=0.6, ls="-.")
    ax_r.set_ylabel(r"$B_{\theta_E}^{\rm cat}$ (at $\Delta t=36$ d)", color="#d62728")
    ax_r.tick_params(axis="y", labelcolor="#d62728")
    ax_r.set_yscale("log")
    ax_r.set_ylim(0.1, 20)

    # Panel (d): Host galaxy redshift zs (lensed vs unlensed)
    ax = axes[1, 1]
    zs_grid = np.linspace(0.05, 4.0, 400)
    ax.plot(zs_grid, kde.pdf_zs_unlensed(zs_grid), "k--", lw=1.8, label=r"Unlensed sGRB $p_{\rm ler}(z_s\mid H_U)$")
    ax.plot(zs_grid, kde.pdf_zs_lensed(zs_grid), color="0.45", lw=1.5, ls=":", label=r"Lensed sGRB $p_{\rm ler}(z_s\mid H_L)$")
    for lbl, dt, col in pair_dts:
        ax.plot(zs_grid, kde.pdf_zs_lensed(zs_grid, dt_days=dt), color=col, lw=1.6, label=lbl)
    ax.set_xlabel(r"Host galaxy / source redshift $z_s$")
    ax.set_ylabel("Probability density")
    ax.set_title(r"(d) Host-Galaxy Redshift Prior & $B_{z_s}^{\rm host}(z_s)$")
    ax.legend(frameon=False, fontsize=8)
    ax_r = ax.twinx()
    ax_r.plot(zs_grid, kde.B_zs_host(zs_grid, dt_days=36.0177), color="#d62728", lw=1.4, alpha=0.75, ls="-.")
    ax_r.axhline(1.0, color="#d62728", lw=0.8, ls=":", alpha=0.5)
    ax_r.set_ylabel(r"$B_{z_s}^{\rm host}(z_s)$ (lensed / unlensed)", color="#d62728")
    ax_r.tick_params(axis="y", labelcolor="#d62728")
    ax_r.set_yscale("log")
    ax_r.set_ylim(0.05, 50)

    fig.savefig(OUT_DIR / "fig2_ler_kde_priors_and_bf.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_ler_kde_priors_and_bf.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_summary() -> None:
    summary = pd.read_csv(OUT_DIR / "pilot_pair_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), constrained_layout=True)

    # Panel (a): Catalog-marginalized B_lens^cat vs completeness f_cat
    ax = axes[0]
    f_grid = np.logspace(-3, 0, 200)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for (_, row), col in zip(summary.iterrows(), colors):
        b_bar = row["B_bar_all_lenscat_gal"]
        b_cat = (1.0 - f_grid) + f_grid * b_bar
        ax.plot(f_grid, b_cat, lw=2.0, color=col,
                label=f"{row['event']} ($\\overline{{B}}={b_bar:.2f}$)")
    ax.axhline(1.0, color="0.4", ls="--", lw=1.0)
    ax.axvspan(1e-3, 1e-2, color="0.85", alpha=0.5, label=r"Estimated `lenscat` completeness ($10^{-3}\!-\!10^{-2}$)")
    ax.set_xscale("log")
    ax.set_xlabel(r"Strong-lens catalog completeness $f_{\rm cat}$")
    ax.set_ylabel(r"Catalog-marginalized $\mathcal{B}_{\rm lens}^{\rm cat}(f_{\rm cat})$")
    ax.set_title("(a) Catalog-Marginalized Lens Bayes Factor (Fermi-GBM)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    # Panel (b): Localization area vs achievable peak B_sky|L (GBM vs Swift-XRT vs Optical)
    ax = axes[1]
    area_grid = np.logspace(-7, 3.5, 300)  # deg^2
    # Approximate peak sky-coincidence Bayes factor ~ 41253 / area
    b_sky_scale = FULL_SKY_DEG2 / area_grid
    ax.plot(area_grid, b_sky_scale, "k-", lw=2.0, label=r"Ideal point-association $B_{\rm sky\mid L} \approx 4\pi / A_{90}$")

    # Mark the 3 pilot GBM pairs
    for (_, row), col in zip(summary.iterrows(), colors):
        ax.scatter([row["joint90_deg2"]], [row["max_B_sky_given_L_map"]],
                   s=85, color=col, edgecolors="k", zorder=5, label=f"{row['event']} (GBM)")

    # Reference follow-up localization regimes
    regimes = [
        ("Swift-BAT (~3')", 7.8e-3, "#9467bd"),
        ("Swift-XRT (~2\")", 9.7e-7, "#d62728"),
        ("Optical/HST (~0.5\")", 6.1e-8, "#8c564b"),
    ]
    for name, a_deg2, col in regimes:
        ax.axvline(a_deg2, color=col, ls="--", lw=1.2, alpha=0.8)
        ax.text(a_deg2 * 1.4, 2e2, name, rotation=90, va="bottom", ha="left", color=col, fontsize=8.5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel(r"Joint 90% Localization Area $A_{90}$ (deg$^2$)")
    ax.set_ylabel(r"Peak Point-Association Sky Factor $B_{\rm sky\mid L}$")
    ax.set_title("(b) Localization Precision Needed for Decisive Lens/Host ID")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    fig.savefig(OUT_DIR / "fig3_candidate_ranking_and_catalog_bf.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig3_candidate_ranking_and_catalog_bf.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    print("Generating fig1_sky_overlap_lenses...")
    plot_fig1_sky_maps()
    print("Generating fig2_ler_kde_priors_and_bf...")
    plot_fig2_kde_priors()
    print("Generating fig3_candidate_ranking_and_catalog_bf...")
    plot_fig3_summary()
    print("All 3 diagnostic figures saved (PNG + PDF).")
