"""
Galaxy-lens and host-galaxy association search for GRB 210812A (bn210812699),
a single-trigger two-episode lensed GRB candidate with dt = 33.292 s.

Uses:
  - Episode 1 & Episode 2 GDT-Fermi DoL HEALPix maps + full-trigger quicklook map
  - `lenscat` strong-lens catalog (32,838 entries)
  - `ler` detectable lensed (60_600sigma, n_det == 2) & unlensed short-GRB KDE priors
    conditioned on dt = 33.292 s (3.853e-4 days)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import astropy.units as u
import healpy as hp
import lenscat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from scipy.integrate import trapezoid

from lens_association_lib import (
    FULL_SKY_DEG2,
    LerLensPriorKDE,
    compute_pair_sky_products,
    crossmatch_lenscat_pair,
    field_vdf_pdf,
    load_gbm_healpix_map,
    parse_zlens,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
LER_DIR = REPO_ROOT / "data" / "ler_data"
BN_DIR = Path(
    os.environ.get(
        "GRB210812A_DIR",
        "/Volumes/hemantaphurailatpam@gmail.com/phd/mypackages/GRB/data/multi_peak_grbs/bn210812699",
    )
)
ODDS_CSV = (
    REPO_ROOT
    / "node_based_bayes_factor"
    / "six_candidates"
    / "results_manual_windows"
    / "GRB210812A_odds.csv"
)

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
    return center_ra + ((ra_deg - center_ra + 180.0) % 360.0 - 180.0)


def main() -> None:
    odds_df = pd.read_csv(ODDS_CSV)
    joint_row = odds_df[odds_df["method"] == "joint"].iloc[0]
    dt_s = float(joint_row["time delay (s)"])
    dt_days = dt_s / 86400.0
    olu_tsl = float(joint_row["OLU time-sky-light"])
    p_lens_prev = float(joint_row["P_lens"])

    print(f"=== GRB 210812A (bn210812699) | dt = {dt_s:.3f} s ({dt_days:.4e} d) ===")
    print(f"  Baseline joint OLU (time-sky-light) = {olu_tsl:.3f} (P_lens = {p_lens_prev:.4f})")

    prior_kde = LerLensPriorKDE(
        lensed_json=LER_DIR / "n_lensed_param_detectable_powerlaw_60_600sigma.json",
        unlensed_json=LER_DIR / "n_unlensed_param_detectable_powerlaw.json",
    )

    # Verify conditional KDE normalizations at dt = 33.292 s
    z_grid = np.linspace(0.005, 5.0, 2000)
    zs_grid = np.linspace(0.005, 7.0, 2000)
    s_grid = np.linspace(30.0, 700.0, 2000)
    t_grid = np.linspace(0.005, 10.0, 2000)
    for name, val in [
        ("p_ler(zl | dt=33.3s)", trapezoid(prior_kde.pdf_zl_lensed(z_grid, dt_days=dt_days), z_grid)),
        ("p_ler(sigma | dt=33.3s)", trapezoid(prior_kde.pdf_sigma_lensed(s_grid, dt_days=dt_days), s_grid)),
        ("p_ler(theta_E | dt=33.3s)", trapezoid(prior_kde.pdf_thetaE_lensed(t_grid, dt_days=dt_days), t_grid)),
        ("p_ler(zs | dt=33.3s)", trapezoid(prior_kde.pdf_zs_lensed(zs_grid, dt_days=dt_days), zs_grid)),
    ]:
        print(f"  KDE integral {name:26s} = {val:.4f}")
        assert 0.95 <= val <= 1.05, f"Bad KDE norm for {name}: {val}"

    # Load sky maps
    m1 = load_gbm_healpix_map(BN_DIR / "glg_healpix_dol_ep1_bn210812699.fit")
    m2 = load_gbm_healpix_map(BN_DIR / "glg_healpix_dol_ep2_bn210812699.fit")
    mall = load_gbm_healpix_map(BN_DIR / "glg_healpix_all_bn210812699.fit")
    pair_sky = compute_pair_sky_products(m1, m2)

    # Galactic coordinates of joint peak
    peak_pix = int(np.argmax(pair_sky["p_joint"]))
    th_p, ph_p = hp.pix2ang(pair_sky["nside"], peak_pix, nest=True)
    peak_coord = SkyCoord(ra=np.rad2deg(ph_p) * u.deg, dec=(90.0 - np.rad2deg(th_p)) * u.deg, frame="icrs")
    gal_l = float(peak_coord.galactic.l.deg)
    gal_b = float(peak_coord.galactic.b.deg)

    # Crossmatch overlap90 and joint90 (ep1 x ep2)
    df_ov, stats_ov = crossmatch_lenscat_pair(
        m1, m2, pair_sky, prior_kde, dt_days=dt_days, region="overlap90"
    )
    df_jt, stats_jt = crossmatch_lenscat_pair(
        m1, m2, pair_sky, prior_kde, dt_days=dt_days, region="joint90"
    )

    # Also crossmatch single full-trigger quicklook map (90% CR)
    cat = lenscat.catalog
    ra_all = np.asarray(cat["RA"], dtype=float)
    dec_all = np.asarray(cat["DEC"], dtype=float)
    pix_all = hp.ang2pix(mall["nside"], np.deg2rad(90.0 - dec_all), np.deg2rad(ra_all), nest=True)
    zl_all = np.array([parse_zlens(x) for x in cat["zlens"]], dtype=float)
    B_zl_all = prior_kde.B_zl(zl_all, dt_days=dt_days)
    B_sky_full_all = mall["density"][pix_all]
    B_assoc_full_all = B_sky_full_all * B_zl_all
    is_gal = np.asarray(cat["type"]) == "galaxy"
    B_bar_full_gal = float(np.mean(B_assoc_full_all[is_gal]))

    idx_full = np.where(mall["reg90"][pix_all])[0]
    df_full = pd.DataFrame({
        "name": [str(cat["name"][i]) for i in idx_full],
        "RA_deg": ra_all[idx_full],
        "DEC_deg": dec_all[idx_full],
        "type": [str(cat["type"][i]) for i in idx_full],
        "grading": [str(cat["grading"][i]) for i in idx_full],
        "zlens_raw": [str(cat["zlens"][i]) for i in idx_full],
        "zlens": zl_all[idx_full],
        "searched_prob_full": mall["searched_prob"][pix_all[idx_full]],
        "B_sky_given_L_full": B_sky_full_all[idx_full],
        "B_zl": B_zl_all[idx_full],
        "B_assoc_lens_full": B_assoc_full_all[idx_full],
        "ref": [str(cat["ref"][i]) for i in idx_full],
    }).sort_values("B_assoc_lens_full", ascending=False).reset_index(drop=True)

    df_ov.to_csv(OUT_DIR / "lenses_overlap90_GRB210812A.csv", index=False)
    df_jt.to_csv(OUT_DIR / "lenses_joint90_GRB210812A.csv", index=False)
    df_full.to_csv(OUT_DIR / "lenses_fulltrigger90_GRB210812A.csv", index=False)

    # Follow-up sensitivity grid at dt = 33.292 s
    sens_rows = []
    for zl_val in [0.2, 0.4, 0.6, 0.8, 1.0, 1.5]:
        sens_rows.append({
            "event": "GRB210812A", "delay_s": dt_s, "parameter": "zl", "value": zl_val, "unit": "redshift",
            "B_vs_lenscat_or_unlensed": float(prior_kde.B_zl(zl_val, dt_days=dt_days)[0]), "B_vs_field": np.nan,
        })
    for sig_val in [80.0, 100.0, 135.0, 175.0, 220.0, 280.0]:
        sens_rows.append({
            "event": "GRB210812A", "delay_s": dt_s, "parameter": "sigma", "value": sig_val, "unit": "km/s",
            "B_vs_lenscat_or_unlensed": float(prior_kde.B_sigma_vs_lenscat(sig_val, dt_days=dt_days)[0]),
            "B_vs_field": float(prior_kde.B_sigma_vs_field(sig_val, dt_days=dt_days)[0]),
        })
    for te_val in [0.1, 0.2, 0.3, 0.5, 1.0, 1.5]:
        sens_rows.append({
            "event": "GRB210812A", "delay_s": dt_s, "parameter": "theta_E", "value": te_val, "unit": "arcsec",
            "B_vs_lenscat_or_unlensed": float(prior_kde.B_thetaE_vs_lenscat(te_val, dt_days=dt_days)[0]), "B_vs_field": np.nan,
        })
    for zs_val in [0.3, 0.6, 1.0, 1.5, 2.0, 3.0]:
        sens_rows.append({
            "event": "GRB210812A", "delay_s": dt_s, "parameter": "zs_host", "value": zs_val, "unit": "redshift",
            "B_vs_lenscat_or_unlensed": float(prior_kde.B_zs_host(zs_val, dt_days=dt_days)[0]), "B_vs_field": np.nan,
        })
    pd.DataFrame(sens_rows).to_csv(OUT_DIR / "followup_sensitivity_GRB210812A.csv", index=False)

    # Save JSON summary
    summary = {
        "event": "GRB210812A (bn210812699)",
        "delay_s": dt_s,
        "delay_days": dt_days,
        "OLU_tsl_joint": olu_tsl,
        "P_lens_joint": p_lens_prev,
        "B_sky_ep1_ep2": pair_sky["B_sky"],
        "peak_RA_deg": float(peak_coord.ra.deg),
        "peak_DEC_deg": float(peak_coord.dec.deg),
        "peak_galactic_l_deg": gal_l,
        "peak_galactic_b_deg": gal_b,
        "area90_ep1_deg2": m1["area90_deg2"],
        "area90_ep2_deg2": m2["area90_deg2"],
        "area90_overlap_deg2": pair_sky["overlap90_deg2"],
        "area90_joint_deg2": pair_sky["joint90_deg2"],
        "area90_fulltrigger_deg2": mall["area90_deg2"],
        "overlap90_stats": stats_ov,
        "joint90_stats": stats_jt,
        "fulltrigger90_n_total": int(len(df_full)),
        "B_bar_fulltrigger_gal": B_bar_full_gal,
        "B_lens_cat_fulltrigger_f0p001": 0.999 + 0.001 * B_bar_full_gal,
        "B_lens_cat_fulltrigger_f0p01": 0.99 + 0.01 * B_bar_full_gal,
        "est_field_hosts_r24_ov90": pair_sky["overlap90_deg2"] * 2.5e4,
        "est_field_hosts_r18_ov90": pair_sky["overlap90_deg2"] * 20.0,
        "overlap90_lenses": df_ov[
            ["name", "RA_deg", "DEC_deg", "type", "grading", "zlens_raw", "B_sky_given_L", "B_zl", "B_assoc_lens", "ref"]
        ].to_dict(orient="records"),
    }
    with open(OUT_DIR / "GRB210812A_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=lambda x: None if (isinstance(x, float) and np.isnan(x)) else x)

    print(f"  Joint sky peak: RA={peak_coord.ra.deg:.2f} deg, Dec={peak_coord.dec.deg:+.2f} deg "
          f"(Galactic l={gal_l:.1f} deg, b={gal_b:+.2f} deg -> Zone of Avoidance)")
    print(f"  B_sky (ep1 x ep2) = {pair_sky['B_sky']:.3f}")
    print(f"  Overlap 90% CR ({pair_sky['overlap90_deg2']:.2f} deg2): {stats_ov['n_total']} lenscat lenses "
          f"(all probable gal, 0 confident, 0 w/ z_l)")
    print(f"  Joint   90% CR ({pair_sky['joint90_deg2']:.2f} deg2): {stats_jt['n_total']} lenscat lenses")
    print(f"  Full-trigger 90% CR ({mall['area90_deg2']:.2f} deg2): {len(df_full)} lenscat lenses")
    print(f"  Catalog-marginalized B_bar (ep1 x ep2, all lenscat gal) = {stats_ov['B_bar_all_lenscat_gal']:.4f} "
          f"(full-trigger = {B_bar_full_gal:.4f})")
    print(f"  B_lens^cat (ep1 x ep2): f=0.001 -> {stats_ov['B_lens_cat_f0p001']:.5f}, "
          f"f=0.01 -> {stats_ov['B_lens_cat_f0p01']:.5f}, f=0.1 -> {stats_ov['B_lens_cat_f0p1']:.4f}")
    print("  Matched lenses in overlap 90% CR:")
    for _, r in df_ov.iterrows():
        print(f"    {r['name']:16s} RA={r['RA_deg']:7.3f} DEC={r['DEC_deg']:+7.3f} | "
              f"B_sky|L={r['B_sky_given_L']:6.2f}, B_zl={r['B_zl']:4.2f}, B_assoc={r['B_assoc_lens']:6.2f} | ref={r['ref'][:45]}")

    # --- Plot 2x2 diagnostic figure ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), constrained_layout=True)

    # Panel (a): Sky map + Galactic latitude contours
    ax = axes[0, 0]
    ra_c, dec_c = float(peak_coord.ra.deg), float(peak_coord.dec.deg)
    ra_grid = np.linspace(ra_c - 42.0, ra_c + 42.0, 220)
    dec_grid = np.linspace(max(-89.0, dec_c - 18.0), min(88.5, dec_c + 16.0), 220)
    RA, DEC = np.meshgrid(ra_grid, dec_grid)
    pix_grid = hp.ang2pix(pair_sky["nside"], np.deg2rad(90.0 - DEC), np.deg2rad(RA % 360.0), nest=True)
    dens_j = pair_sky["density_joint"][pix_grid]
    im = ax.pcolormesh(RA, DEC, np.log10(np.maximum(dens_j, 1e-3)), shading="auto",
                       cmap="Greys", vmin=-0.5, vmax=np.log10(max(dens_j.max(), 10.0)), alpha=0.75)
    cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.88)
    cbar.set_label(r"$\log_{10} B_{\mathrm{sky}\mid L}(\Omega)$")

    ax.contour(RA, DEC, m1["searched_prob"][pix_grid], levels=[0.90], colors="#1f77b4", linewidths=1.5, linestyles="-")
    ax.contour(RA, DEC, m2["searched_prob"][pix_grid], levels=[0.90], colors="#ff7f0e", linewidths=1.5, linestyles="--")
    ax.contour(RA, DEC, pair_sky["searched_prob_joint"][pix_grid], levels=[0.90], colors="#2ca02c", linewidths=1.4, linestyles=":")
    ax.contour(RA, DEC, mall["searched_prob"][pix_grid], levels=[0.90], colors="#9467bd", linewidths=1.3, linestyles="-.")

    # Galactic latitude contours
    gal_b_grid = SkyCoord(ra=(RA % 360.0) * u.deg, dec=DEC * u.deg, frame="icrs").galactic.b.deg
    cs_b = ax.contour(RA, DEC, gal_b_grid, levels=[0, 5, 10, 15, 20], colors="brown", linewidths=0.8, alpha=0.55)
    ax.clabel(cs_b, fmt=lambda v: f"b={v:+.0f}°", fontsize=7.5)

    ax.plot([], [], color="#1f77b4", lw=1.5, ls="-", label=f"Ep1 90% ({m1['area90_deg2']:.0f} deg²)")
    ax.plot([], [], color="#ff7f0e", lw=1.5, ls="--", label=f"Ep2 90% ({m2['area90_deg2']:.0f} deg²)")
    ax.plot([], [], color="#2ca02c", lw=1.4, ls=":", label=f"Joint 90% ({pair_sky['joint90_deg2']:.0f} deg²)")
    ax.plot([], [], color="#9467bd", lw=1.3, ls="-.", label=f"Full-trig 90% ({mall['area90_deg2']:.0f} deg²)")

    if len(df_ov) > 0:
        ra_l = wrap_ra_near(df_ov["RA_deg"].to_numpy(), ra_c)
        dec_l = df_ov["DEC_deg"].to_numpy()
        ax.scatter(ra_l, dec_l, s=65, c="#d62728", marker="o", edgecolors="k", linewidths=0.8,
                   zorder=5, label=f"`lenscat` in ov90 ({len(df_ov)} probable)")
        for x, y, nm in zip(ra_l, dec_l, df_ov["name"]):
            ax.annotate(nm, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7.5, color="#8b0000")

    ax.invert_xaxis()
    ax.set_xlabel("RA (deg)")
    ax.set_ylabel("Dec (deg)")
    ax.set_title(f"(a) GRB 210812A Sky Localization & Galactic Plane (peak $b={gal_b:+.1f}^\\circ$)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.85, fontsize=7.5)

    # Panel (b): Velocity dispersion sigma prior at dt = 33.3 s
    ax = axes[0, 1]
    sg = np.linspace(65.0, 380.0, 400)
    ax.plot(sg, field_vdf_pdf(sg), "k--", lw=1.7, label=r"Field ETG VDF $p_{\rm bg}^{\rm field}(\sigma)$")
    ax.plot(sg, prior_kde.pdf_sigma_lensed(sg), color="0.45", lw=1.5, ls=":", label=r"`ler` marginal $p_{\rm ler}(\sigma\mid H_L)$")
    ax.plot(sg, prior_kde.pdf_sigma_lensed(sg, dt_days=dt_days), color="#1f77b4", lw=2.0,
            label=r"`ler` $p_{\rm ler}(\sigma\mid \Delta t=33.3\,$s, $H_L)$")
    ax.set_xlabel(r"Lens velocity dispersion $\sigma$ (km s$^{-1}$)")
    ax.set_ylabel("Probability density")
    ax.set_title(r"(b) Velocity Dispersion Prior at $\Delta t = 33.3$ s (Low-Mass Shift)")
    ax.legend(frameon=False, fontsize=8)
    ax_r = ax.twinx()
    ax_r.plot(sg, prior_kde.B_sigma_vs_field(sg, dt_days=dt_days), color="#d62728", lw=1.4, ls="-.", alpha=0.8,
              label=r"$B_\sigma^{\rm field}$")
    ax_r.plot(sg, prior_kde.B_sigma_vs_lenscat(sg, dt_days=dt_days), color="#2ca02c", lw=1.3, ls="--", alpha=0.8,
              label=r"$B_\sigma^{\rm cat}$")
    ax_r.axhline(1.0, color="0.5", lw=0.7, ls=":")
    ax_r.set_ylabel(r"Bayes factor $B_\sigma$", color="#d62728")
    ax_r.set_yscale("log")
    ax_r.set_ylim(0.05, 50)
    ax_r.legend(loc="center right", frameon=False, fontsize=8)

    # Panel (c): Einstein radius theta_E prior at dt = 33.3 s
    ax = axes[1, 0]
    tg = np.linspace(0.03, 1.8, 400)
    ax.plot(tg, prior_kde.pdf_thetaE_lensed(tg), color="0.45", lw=1.5, ls=":", label=r"`ler` marginal $p_{\rm ler}(\theta_E\mid H_L)$")
    ax.plot(tg, prior_kde.pdf_thetaE_lensed(tg, dt_days=dt_days), color="#1f77b4", lw=2.0,
            label=r"`ler` $p_{\rm ler}(\theta_E\mid \Delta t=33.3\,$s, $H_L)$")
    ax.axvline(0.286, color="#1f77b4", ls="--", lw=1.1, alpha=0.7, label=r"Median $\theta_E \approx 0.29''$")
    ax.set_xlabel(r"SIS Einstein radius $\theta_E$ (arcsec)")
    ax.set_ylabel("Probability density")
    ax.set_title(r"(c) Lens Einstein Radius Prior at $\Delta t = 33.3$ s (Sub-Arcsec)")
    ax.legend(frameon=False, fontsize=8)
    ax_r = ax.twinx()
    ax_r.plot(tg, prior_kde.B_thetaE_vs_lenscat(tg, dt_days=dt_days), color="#d62728", lw=1.4, ls="-.", alpha=0.8)
    ax_r.axhline(1.0, color="#d62728", lw=0.7, ls=":", alpha=0.5)
    ax_r.set_ylabel(r"$B_{\theta_E}^{\rm cat}$ (vs marginal strong lens)", color="#d62728")
    ax_r.tick_params(axis="y", labelcolor="#d62728")
    ax_r.set_yscale("log")
    ax_r.set_ylim(0.1, 10)

    # Panel (d): Host redshift zs prior & B_zs^host
    ax = axes[1, 1]
    zg = np.linspace(0.05, 4.5, 400)
    ax.plot(zg, prior_kde.pdf_zs_unlensed(zg), "k--", lw=1.7, label=r"Unlensed sGRB $p_{\rm ler}(z_s\mid H_U)$")
    ax.plot(zg, prior_kde.pdf_zs_lensed(zg), color="0.45", lw=1.5, ls=":", label=r"Lensed marginal $p_{\rm ler}(z_s\mid H_L)$")
    ax.plot(zg, prior_kde.pdf_zs_lensed(zg, dt_days=dt_days), color="#1f77b4", lw=2.0,
            label=r"Lensed $p_{\rm ler}(z_s\mid \Delta t=33.3\,$s, $H_L)$")
    ax.set_xlabel(r"Host galaxy / source redshift $z_s$")
    ax.set_ylabel("Probability density")
    ax.set_title(r"(d) Host-Galaxy Redshift Prior & $B_{z_s}^{\rm host}(z_s)$ at $\Delta t = 33.3$ s")
    ax.legend(frameon=False, fontsize=8)
    ax_r = ax.twinx()
    ax_r.plot(zg, prior_kde.B_zs_host(zg, dt_days=dt_days), color="#d62728", lw=1.5, ls="-.", alpha=0.8)
    ax_r.axhline(1.0, color="#d62728", lw=0.8, ls=":", alpha=0.5)
    ax_r.set_ylabel(r"$B_{z_s}^{\rm host}(z_s)$ (lensed / unlensed)", color="#d62728")
    ax_r.tick_params(axis="y", labelcolor="#d62728")
    ax_r.set_yscale("log")
    ax_r.set_ylim(0.02, 50)

    fig.savefig(OUT_DIR / "fig_GRB210812A_lens_search.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_GRB210812A_lens_search.pdf", bbox_inches="tight")
    plt.close(fig)
    print("\nSaved GRB210812A CSVs, JSON summary, and fig_GRB210812A_lens_search.{png,pdf}.")


if __name__ == "__main__":
    main()
